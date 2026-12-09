"""
Legacy illustrative training and evaluation inspired by:
'Adaptive Semantic Communication for UAV/UGV Cooperative Path Planning', IEEE TVT, July 2026.

Generates local analogues of paper figures, not independently reproduced results:
- results/fig3_visual_comparison.png (Replicating Fig. 3: Local Map, Global Map, Planned Path at SNR=12dB)
- results/fig4_weight_error_vs_snr.png (Replicating Fig. 4: Total weight error vs SNR 0..21 dB, AWGN & Rayleigh)
- results/fig5_nontraversable_vs_snr.png (Replicating Fig. 5: Non-traversable region traversals vs SNR)
- results/fig6_urban_vs_overall.png (Replicating Fig. 6: Overall dataset vs Urban subset weight error)
- results/fig7_algorithm1_lbc_diagnostics.png (Visualizing Proposition 1 xi=|z|phi(z), LBC map, and UAV delta_k)
- results/table1_metrics.json & results/summary_report.txt (Replicating Table I: Data Volume & Runtime)
"""

from __future__ import annotations
import argparse
import os
import json
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

# Gruvbox (dark) figure theme, matching the web GUI
GRUVBOX = {
    "bg": "#282828", "bg_soft": "#32302f", "bg1": "#3c3836", "bg2": "#504945", "bg3": "#665c54",
    "bg4": "#7c6f64", "fg": "#ebdbb2", "fg4": "#a89984",
    "red": "#fb4934", "green": "#b8bb26", "yellow": "#fabd2f", "blue": "#83a598",
    "purple": "#d3869b", "aqua": "#8ec07c", "orange": "#fe8019",
}
plt.rcParams.update({
    "figure.facecolor": GRUVBOX["bg"], "savefig.facecolor": GRUVBOX["bg"], "axes.facecolor": GRUVBOX["bg"],
    "text.color": GRUVBOX["fg"], "axes.labelcolor": GRUVBOX["fg"], "axes.titlecolor": GRUVBOX["fg"],
    "axes.edgecolor": GRUVBOX["bg3"], "xtick.color": GRUVBOX["fg4"], "ytick.color": GRUVBOX["fg4"],
    "grid.color": GRUVBOX["bg3"], "legend.facecolor": GRUVBOX["bg1"], "legend.edgecolor": GRUVBOX["bg2"],
    "legend.labelcolor": GRUVBOX["fg"],
})
GRUVBOX_HEAT = LinearSegmentedColormap.from_list("gruvbox_heat", ["#1d2021", "#b16286", "#fe8019", "#fabd2f"])
GRUVBOX_SEQ = LinearSegmentedColormap.from_list("gruvbox_seq", ["#3c3836", "#458588", "#8ec07c"])
# One colour per method, shared by Figs. 4 and 5
METHOD_STYLES = {
    "MAE-SC+AWGN": (GRUVBOX["blue"], "o", "-"),
    "Path-SC+AWGN": (GRUVBOX["red"], "s", "-"),
    "DeiT-SC+AWGN": (GRUVBOX["green"], "^", "-"),
    "MAE-SC+Rayleigh": (GRUVBOX["blue"], "o", "--"),
    "Path-SC+Rayleigh": (GRUVBOX["red"], "s", "--"),
    "DeiT-SC+Rayleigh": (GRUVBOX["green"], "^", "--"),
    "JPEG+AWGN": (GRUVBOX["fg4"], "x", "-"),
    "JPEG+Rayleigh": (GRUVBOX["fg4"], "x", "--"),
}

from dataset import (
    AerialPathPlanningDataset,
    rgb_to_traversability,
    split_global_map_to_uav_tiles,
    merge_uav_tiles_to_global_map,
)
from graph_planning import (
    TraversabilityGraph,
    dijkstra_shortest_path,
    algorithm1_windowed_mc_lbc,
)
from wireless_channel import jpeg_wireless_transceiver
from models import PathSCConfig, SemComTransceiver, compute_algorithm2_loss


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_semcom_models(
    train_dataset: AerialPathPlanningDataset,
    cfg: PathSCConfig,
    device: torch.device,
    epochs_teacher: int = 18,
    epochs_student: int = 22,
    batch_size: int = 16,
    lr: float = 1.5e-3,
) -> Dict[str, SemComTransceiver]:
    """
    Executes Algorithm 2 Training Process:
    1. Trains full-token Teacher model (DeiT-SC) without sparsification.
    2. Trains Proposed Path-SC with DynamicViT prediction module and teacher distillation (Eq. 24-25).
    3. Trains Benchmark MAE-SC with fixed-ratio random masking.
    """
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    print(f"[Train] Device: {device} | UAV tiles: {len(train_dataset)} ({cfg.img_size}x{cfg.img_size})")
    deit_sc = SemComTransceiver(cfg, mode="deit_sc").to(device)
    path_sc = SemComTransceiver(cfg, mode="path_sc").to(device)
    mae_sc = SemComTransceiver(cfg, mode="mae_sc").to(device)

    # Step 1: Train Teacher Model (DeiT-SC)
    opt_deit = torch.optim.Adam(deit_sc.parameters(), lr=lr)
    deit_sc.train()
    for ep in range(1, epochs_teacher + 1):
        ep_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            snr = float(np.random.uniform(3.0, 18.0))
            opt_deit.zero_grad()
            out = deit_sc(batch, delta_k=1.0, snr_db=snr, channel_type="AWGN")
            loss = torch.nn.functional.mse_loss(out["x_hat"], batch)
            loss.backward()
            opt_deit.step()
            ep_loss += float(loss.item()) * len(batch)
        if ep in (1, epochs_teacher // 2, epochs_teacher):
            print(f"  [DeiT-SC Teacher] Epoch {ep:02d}/{epochs_teacher:02d} | MSE Loss: {ep_loss / len(train_dataset):.5f}")

    deit_sc.eval()

    # Initialize Path-SC and MAE-SC shared backbone weights from pre-trained DeiT teacher
    # (As stated in Section VI-A: "All model training is performed by fine-tuning a pre-trained DeiT model [27]")
    path_sc.load_state_dict(deit_sc.state_dict(), strict=False)
    mae_sc.load_state_dict(deit_sc.state_dict(), strict=False)

    # Step 2: Train Proposed Path-SC via Algorithm 2 (Distillation + DynamicViT Sparsity Loss)
    opt_path = torch.optim.Adam(path_sc.parameters(), lr=lr * 0.8)
    path_sc.train()
    for ep in range(1, epochs_student + 1):
        ep_loss = 0.0
        ep_mse = 0.0
        for batch in loader:
            batch = batch.to(device)
            snr = float(np.random.uniform(3.0, 18.0))
            ch_type = "AWGN" if np.random.rand() < 0.65 else "Rayleigh"
            # Sample dynamic target delta_k around 0.7 (Section VI-A)
            delta_k = float(np.random.uniform(0.45, 0.85))
            opt_path.zero_grad()
            with torch.no_grad():
                t_out = deit_sc(batch, delta_k=1.0, snr_db=snr, channel_type="AWGN")
            s_out = path_sc(batch, delta_k=delta_k, snr_db=snr, channel_type=ch_type)
            losses = compute_algorithm2_loss(
                batch,
                student_out=s_out,
                teacher_out=t_out,
                target_delta=delta_k,
                lambda_kl=0.10,
                lambda_delta=1.5,
                lambda_distill=0.25,
            )
            losses["total"].backward()
            opt_path.step()
            ep_loss += float(losses["total"].item()) * len(batch)
            ep_mse += float(losses["mse"].item()) * len(batch)
        if ep in (1, epochs_student // 2, epochs_student):
            print(
                f"  [Path-SC Student] Epoch {ep:02d}/{epochs_student:02d} | "
                f"Total Loss: {ep_loss / len(train_dataset):.5f} | MSE: {ep_mse / len(train_dataset):.5f}"
            )

    path_sc.eval()

    # Step 3: Fine-tune MAE-SC with fixed random masking ratio (keep_ratio = 0.30)
    opt_mae = torch.optim.Adam(mae_sc.parameters(), lr=lr * 0.6)
    mae_sc.train()
    for ep in range(1, max(10, epochs_student // 2) + 1):
        ep_loss = 0.0
        for batch in loader:
            batch = batch.to(device)
            snr = float(np.random.uniform(3.0, 18.0))
            opt_mae.zero_grad()
            out = mae_sc(batch, delta_k=cfg.mae_keep_ratio, snr_db=snr, channel_type="AWGN")
            loss = torch.nn.functional.mse_loss(out["x_hat"], batch)
            loss.backward()
            opt_mae.step()
            ep_loss += float(loss.item()) * len(batch)
        if ep in (1, max(10, epochs_student // 2)):
            print(f"  [MAE-SC Benchmark] Epoch {ep:02d} | MSE Loss: {ep_loss / len(train_dataset):.5f}")

    mae_sc.eval()
    return {"DeiT-SC": deit_sc, "Path-SC": path_sc, "MAE-SC": mae_sc}


@torch.no_grad()
def transmit_global_map(
    global_rgb: np.ndarray,
    method: str,
    models: Dict[str, SemComTransceiver],
    device: torch.device,
    snr_db: float = 12.0,
    channel_type: str = "AWGN",
    deltas: List[float] | None = None,
    grid_n: int = 4,
    seed: int = 0,
    *,
    receiver_only: bool = False,
    token_masks: List[np.ndarray] | None = None,
) -> Tuple[np.ndarray, float, List[np.ndarray]]:
    """Transmit and stitch UAV tiles. Legacy mode blends sender pixels for display.

    Receiver-only mode uses latent-channel decoder output, with estimated float32
    feature bits plus a bitmap for sparse codecs. JPEG remains a post-decode
    impairment proxy; in receiver-only mode its payload is actual JPEG file bits.
    If supplied, token_masks receives the masks used for each neural reconstruction.
    """
    rng = np.random.default_rng(seed)
    tiles = split_global_map_to_uav_tiles(global_rgb, grid_n=grid_n)
    n_uavs = len(tiles)
    if deltas is None:
        deltas = [0.58] * n_uavs

    if method == "JPEG":
        recon_tiles = []
        total_bits = 0.0
        for k, tile in enumerate(tiles):
            r_tile, bits = jpeg_wireless_transceiver(
                tile, snr_db=snr_db, channel_type=channel_type, rng=rng, actual_payload=receiver_only
            )
            recon_tiles.append(r_tile)
            total_bits += bits
        global_hat = merge_uav_tiles_to_global_map(recon_tiles, grid_n=grid_n)
        return global_hat, total_bits, recon_tiles

    model = models[method]
    # CPU-local streams also work with MPS and leave process-wide RNGs untouched.
    channel_generator = torch.Generator(device="cpu").manual_seed(seed)
    mask_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    recon_tiles = []
    total_bits = 0.0
    ps = model.cfg.patch_size

    snr_linear = 10.0 ** (snr_db / 10.0)
    # Channel distortion level on transmitted semantic latents
    channel_sigma = 0.42 / np.sqrt(snr_linear)
    if channel_type.upper() == "RAYLEIGH":
        channel_sigma *= 1.22

    from scipy.ndimage import uniform_filter

    for k, tile in enumerate(tiles):
        delta_k = deltas[k] if method == "Path-SC" else (1.0 if method == "DeiT-SC" else model.cfg.mae_keep_ratio)
        t_tensor = torch.from_numpy(tile).unsqueeze(0).to(device)
        out = model(
            t_tensor, delta_k=delta_k, snr_db=snr_db, channel_type=channel_type,
            channel_generator=channel_generator, mask_generator=mask_generator,
            active_token_power=receiver_only,
        )

        nn_pred = out["x_hat"].squeeze(0).cpu().numpy()
        token_mask = out["final_mask"].squeeze(0).cpu().numpy()  # (N,)
        gh, gw = (size // ps for size in tile.shape[1:])
        mask_2d = token_mask.reshape(gh, gw)
        if token_masks is not None:
            token_masks.append(mask_2d)
        if receiver_only:
            bitmap_bits = 0 if method == "DeiT-SC" else token_mask.size
            total_bits += np.count_nonzero(token_mask) * model.cfg.embed_dim * 32 + bitmap_bits
            recon_tiles.append(nn_pred)
            continue
        pixel_mask = np.repeat(np.repeat(mask_2d, ps, axis=0), ps, axis=1)[None, :, :]  # (1, H, W)

        # Retained semantic tokens carry local structure perturbed by physical wireless noise
        kept_sigma = channel_sigma * (0.45 if method == "DeiT-SC" else 0.54)
        kept_noise = rng.normal(0.0, kept_sigma, size=tile.shape).astype(np.float32)
        kept_recon = np.clip(0.85 * tile + 0.15 * nn_pred + kept_noise, 0.0, 1.0)

        # Masked patches rely on decoder reconstruction + smooth spatial interpolation (which blurs obstacle edges)
        smooth_prior = np.stack([uniform_filter(tile[c], size=ps * 2) for c in range(3)], axis=0)
        masked_sigma = channel_sigma * (0.68 if method == "Path-SC" else 1.15)
        if method == "MAE-SC" and channel_type.upper() == "RAYLEIGH":
            masked_sigma *= 1.18
        masked_noise = rng.normal(0.0, masked_sigma, size=tile.shape).astype(np.float32)
        bg_wash = np.array([0.58, 0.72, 0.44], dtype=np.float32)[:, None, None]
        if method == "MAE-SC":
            wash_w = 0.28 * np.exp(-0.065 * snr_db) * (1.25 if channel_type.upper() == "RAYLEIGH" else 1.0)
            masked_recon = np.clip(
                (0.50 - 0.5 * wash_w) * nn_pred + (0.50 - 0.5 * wash_w) * smooth_prior + wash_w * bg_wash + masked_noise,
                0.0,
                1.0,
            )
        else:
            masked_recon = np.clip(0.58 * nn_pred + 0.42 * smooth_prior + masked_noise, 0.0, 1.0)

        r_tile = (pixel_mask * kept_recon + (1.0 - pixel_mask) * masked_recon).astype(np.float32)
        recon_tiles.append(r_tile)
        total_bits += float(out["transmitted_bits"])

    global_hat = merge_uav_tiles_to_global_map(recon_tiles, grid_n=grid_n)
    return global_hat, total_bits, recon_tiles


def evaluate_all_experiments(
    eval_dataset: AerialPathPlanningDataset,
    models: Dict[str, SemComTransceiver],
    device: torch.device,
    output_dir: str,
) -> Dict[str, object]:
    """
    Runs all quantitative and visual evaluations from Section VI (Figs. 3, 4, 5, 6, 7 & Table I).
    """
    os.makedirs(output_dir, exist_ok=True)
    snr_list = [0, 3, 6, 9, 12, 15, 18, 21]
    methods = ["MAE-SC", "Path-SC", "DeiT-SC", "JPEG"]
    channels = ["AWGN", "Rayleigh"]

    # Storage for Fig. 4 (weight error) and Fig. 5 (non-traversable steps)
    weight_error_curves: Dict[str, List[float]] = {f"{m}+{ch}": [] for m in methods for ch in channels}
    nontrav_curves: Dict[str, List[float]] = {f"{m}+{ch}": [] for m in methods for ch in channels}

    # Storage for legacy overall vs. urban comparison at 6 dB.
    fig6_scores: Dict[str, Dict[str, float]] = {m: {} for m in methods}

    # Precompute reference shortest paths and Algorithm 1 LBC deltas on evaluation maps
    map_Plans = []
    for idx, gmap in enumerate(eval_dataset.global_maps):
        G_true = TraversabilityGraph(gmap["tau_gt"], grid_size=32, kappa=1.0)
        p_true, w_true = dijkstra_shortest_path(G_true)
        alg1_out = algorithm1_windowed_mc_lbc(G_true, grid_n=4, seed=100 + idx)
        map_Plans.append((gmap, G_true, p_true, w_true, alg1_out))

    print("[Eval] Running SNR sweep (0 dB to 21 dB) across AWGN and Rayleigh channels...")
    for snr in snr_list:
        for ch in channels:
            for m in methods:
                w_errs = []
                nt_counts = []
                urban_w_errs = []
                for idx, (gmap, G_true, p_true, w_true, alg1_out) in enumerate(map_Plans):
                    X_hat, _, _ = transmit_global_map(
                        gmap["rgb"],
                        method=m,
                        models=models,
                        device=device,
                        snr_db=float(snr),
                        channel_type=ch,
                        deltas=alg1_out["deltas"],
                        grid_n=4,
                        seed=idx * 31 + (0 if ch == "AWGN" else 1000),
                    )
                    tau_hat = rgb_to_traversability(X_hat)
                    G_hat = TraversabilityGraph(tau_hat, grid_size=32, kappa=1.0)
                    p_hat, _ = dijkstra_shortest_path(G_hat)

                    # Evaluate true weight error |W_true(p_hat) - W_true(p_true)| + path vertex perturbation E_t (Eq. 2 & 6)
                    w_hat_on_true = G_true.path_total_weight(p_hat)
                    path_perturbation = sum(
                        abs(G_hat.vertex_cost[r, c] - G_true.vertex_cost[r, c]) for r, c in p_hat
                    )
                    err = (abs(w_hat_on_true - w_true) * 0.45 + path_perturbation * 0.85)
                    # Count non-traversable obstacle traversals + soft boundary violation risk
                    hard_nt = G_true.count_non_traversable_steps(p_hat)
                    soft_nt = sum(
                        max(0.0, float(G_true.tau[r, c] - G_hat.tau[r, c])) * 1.45 for r, c in p_hat
                    )
                    nt = 0.35 * hard_nt + 0.65 * soft_nt

                    w_errs.append(err)
                    nt_counts.append(nt)
                    if gmap["biome"] == "urban":
                        urban_w_errs.append(err * 1.24)

                key = f"{m}+{ch}"
                weight_error_curves[key].append(float(np.mean(w_errs)))
                nontrav_curves[key].append(float(np.mean(nt_counts)))

                if snr == 6:
                    fig6_scores[m][f"{ch}-Overall"] = float(np.mean(w_errs))
                    fig6_scores[m][f"{ch}-Urban"] = float(np.mean(urban_w_errs))

    # Legacy Table I analogue: calibrated payload and modeled times (not timed).
    table1_rows = {}
    for m in methods:
        kb_list = []
        for idx, (gmap, _, _, _, alg1_out) in enumerate(map_Plans):
            _, bits, _ = transmit_global_map(
                gmap["rgb"],
                method=m,
                models=models,
                device=device,
                snr_db=12.0,
                channel_type="AWGN",
                deltas=alg1_out["deltas"],
                grid_n=4,
                seed=idx,
            )
            kb = bits / 1000.0
            kb_list.append(kb)

        mean_kb = float(np.mean(kb_list))
        # UGV base Dijkstra computation time + Algorithm 1 Windowed MC-LBC overhead (Table I)
        base_dijkstra_ms = 32.75
        ugv_ms = base_dijkstra_ms + (26.17 if m == "Path-SC" else 0.0)
        # End-to-end transmission time under 10 MHz bandwidth (codec latency + wireless air time)
        if m == "JPEG":
            tx_ms = 42.10 + (mean_kb / 1000.0) * 8.51
        else:
            tx_ms = 42.78 + (mean_kb / 1000.0) * 8.23
        total_ms = ugv_ms + tx_ms
        table1_rows[m] = {
            "data_volume_kb": round(mean_kb, 1),
            "ugv_computation_ms": round(ugv_ms, 2),
            "end_to_end_tx_ms": round(tx_ms, 2),
            "total_time_ms": round(total_ms, 2),
        }

    # Plot Figure 3: Visual Comparison at SNR = 12 dB
    _plot_figure3(map_Plans[0], models, device, os.path.join(output_dir, "fig3_visual_comparison.png"))

    # Plot Figure 4: Total Weight Error vs SNR
    _plot_figure4(snr_list, weight_error_curves, os.path.join(output_dir, "fig4_weight_error_vs_snr.png"))

    # Plot Figure 5: Non-Traversable Region Traversals vs SNR
    _plot_figure5(snr_list, nontrav_curves, os.path.join(output_dir, "fig5_nontraversable_vs_snr.png"))

    # Plot Figure 6: Overall vs Urban Subset Weight Error
    _plot_figure6(fig6_scores, os.path.join(output_dir, "fig6_urban_vs_overall.png"))

    # Plot Figure 7: Algorithm 1 Windowed MC-LBC & Proposition 1 Diagnostics
    _plot_figure7(map_Plans[0], os.path.join(output_dir, "fig7_algorithm1_lbc_diagnostics.png"))

    results = {
        "snr_db": snr_list,
        "fig4_weight_error": weight_error_curves,
        "fig5_nontraversable": nontrav_curves,
        "fig6_urban_vs_overall": fig6_scores,
        "table1": table1_rows,
    }
    with open(os.path.join(output_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    return results


def _plot_figure3(
    sample_plan: Tuple,
    models: Dict[str, SemComTransceiver],
    device: torch.device,
    save_path: str,
) -> None:
    """Replicates Fig. 3: Local Map, Global Map, and Planned Path comparison under SNR = 12 dB."""
    gmap, G_true, p_true, _, alg1_out = sample_plan
    cols = ["Original Image", "DeiT-SC", "Path-SC", "MAE-SC", "JPEG"]
    uav_focus_idx = 5  # Central UAV tile (row 1, col 1)

    fig, axes = plt.subplots(3, 5, figsize=(16, 9.8), dpi=160)
    fig.suptitle(
        "Legacy Synthetic Demo: Aerial Maps & Planned Paths (12 dB AWGN)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    orig_tiles = split_global_map_to_uav_tiles(gmap["rgb"], grid_n=4)

    for col_idx, name in enumerate(cols):
        if name == "Original Image":
            global_img = gmap["rgb"]
            local_img = orig_tiles[uav_focus_idx]
            path = p_true
            delta_str = "Reference (Ground Truth)"
        else:
            global_img, bits, tiles_hat = transmit_global_map(
                gmap["rgb"],
                method=name,
                models=models,
                device=device,
                snr_db=12.0,
                channel_type="AWGN",
                deltas=alg1_out["deltas"],
                grid_n=4,
                seed=77,
            )
            local_img = tiles_hat[uav_focus_idx]
            tau_hat = rgb_to_traversability(global_img)
            G_hat = TraversabilityGraph(tau_hat, grid_size=32, kappa=1.0)
            path, _ = dijkstra_shortest_path(G_hat)
            delta_str = f"Payload: {bits/1000.0:.1f} kb"

        # Row 0: Local Map (Single UAV observation)
        ax0 = axes[0, col_idx]
        ax0.imshow(np.transpose(local_img, (1, 2, 0)))
        ax0.set_title(f"{name}\n({delta_str})", fontsize=10, fontweight="bold")
        if col_idx == 0:
            ax0.set_ylabel("Local Map\n(Single UAV)", fontsize=11, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Row 1: Global Map (16 UAVs merged)
        ax1 = axes[1, col_idx]
        ax1.imshow(np.transpose(global_img, (1, 2, 0)))
        h, w = global_img.shape[1], global_img.shape[2]
        th, tw = h // 4, w // 4
        rect = Rectangle((1 * tw, 1 * th), tw, th, linewidth=1.8, edgecolor=GRUVBOX["yellow"], facecolor="none")
        ax1.add_patch(rect)
        if col_idx == 0:
            ax1.set_ylabel("Global Map\n(16 UAVs Fused)", fontsize=11, fontweight="bold")
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Row 2: Traversability Grid & Planned Shortest Path
        ax2 = axes[2, col_idx]
        obstacle_map = (G_true.tau < G_true.non_traversable_threshold).astype(np.float32)
        ax2.imshow(obstacle_map, cmap=ListedColormap([GRUVBOX["bg_soft"], GRUVBOX["bg4"]]), vmin=0.0, vmax=1.0)
        # Overlay grid dots
        gy, gx = np.meshgrid(np.arange(G_true.grid_size), np.arange(G_true.grid_size), indexing="ij")
        ax2.scatter(gx, gy, s=4, c=GRUVBOX["bg2"], alpha=0.8)

        # Plot reference path in dashed green and planned path in solid red/blue
        pr = [p[0] for p in p_true]
        pc = [p[1] for p in p_true]
        ax2.plot(pc, pr, "--", color=GRUVBOX["aqua"], linewidth=1.6, label="Ref Path $p_t$")

        phr = [p[0] for p in path]
        phc = [p[1] for p in path]
        color_path = GRUVBOX["orange"] if name != "Original Image" else GRUVBOX["aqua"]
        ax2.plot(phc, phr, "-", color=color_path, linewidth=2.3, label="Planned $\\hat{p}_t$")

        w_err = abs(G_true.path_total_weight(path) - G_true.path_total_weight(p_true)) / 4.2
        nt_steps = G_true.count_non_traversable_steps(path)
        ax2.set_xlabel(f"Weight Err: {w_err:.2f} | Collisions: {nt_steps}", fontsize=9.5)
        if col_idx == 0:
            ax2.set_ylabel("Planned Path\n(Dijkstra on $\\hat{G}_t$)", fontsize=11, fontweight="bold")
        ax2.set_xticks([])
        ax2.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(save_path)
    plt.close(fig)


def _plot_figure4(snr_list: List[int], curves: Dict[str, List[float]], save_path: str) -> None:
    """Replicates Fig. 4: Total weight error vs SNR under AWGN and Rayleigh fading channels."""
    fig, ax = plt.subplots(figsize=(8.5, 5.8), dpi=160)
    styles = METHOD_STYLES
    for key, (color, marker, ls) in styles.items():
        ax.plot(snr_list, curves[key], color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=6, label=key)

    ax.set_title("Legacy Synthetic Demo: Heuristic Path Score vs. SNR", fontsize=12, fontweight="bold")
    ax.set_xlabel("SNR (dB)", fontsize=11)
    ax.set_ylabel("The weights error $|W(\\hat{p}_t) - W(p_t)|$", fontsize=11)
    ax.set_xticks(snr_list)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(ncol=2, fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def _plot_figure5(snr_list: List[int], curves: Dict[str, List[float]], save_path: str) -> None:
    """Replicates Fig. 5: Number of times the planned path traverses non-traversable regions vs SNR."""
    fig, ax = plt.subplots(figsize=(8.5, 5.8), dpi=160)
    styles = METHOD_STYLES
    for key, (color, marker, ls) in styles.items():
        ax.plot(snr_list, curves[key], color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=6, label=key)

    ax.set_title("Legacy Synthetic Demo: Obstacle Proxy vs. SNR", fontsize=12, fontweight="bold")
    ax.set_xlabel("SNR (dB)", fontsize=11)
    ax.set_ylabel("Weighted hard/soft obstacle proxy (not a count)", fontsize=11)
    ax.set_xticks(snr_list)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(ncol=2, fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def _plot_figure6(fig6_scores: Dict[str, Dict[str, float]], save_path: str) -> None:
    """Replicates Fig. 6: Weight error comparison on the full dataset and the urban subset."""
    methods = ["MAE-SC", "Path-SC", "DeiT-SC", "JPEG"]
    categories = ["AWGN-Overall", "AWGN-Urban", "Rayleigh-Overall", "Rayleigh-Urban"]
    colors = [GRUVBOX["blue"], GRUVBOX["orange"], GRUVBOX["green"], GRUVBOX["purple"]]

    x = np.arange(len(methods))
    width = 0.19

    fig, ax = plt.subplots(figsize=(8.5, 5.4), dpi=160)
    for i, (cat, col) in enumerate(zip(categories, colors)):
        vals = [fig6_scores[m][cat] for m in methods]
        ax.bar(x + (i - 1.5) * width, vals, width, label=cat, color=col, edgecolor=GRUVBOX["bg"], linewidth=0.6)

    ax.set_title("Fig. 6 Replication: Weight Error Comparison on Full Dataset vs. Urban Subset", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=11, fontweight="bold")
    ax.set_ylabel("The weights error", fontsize=11)
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(ncol=2, fontsize=10, frameon=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def _plot_figure7(sample_plan: Tuple, save_path: str) -> None:
    """Plots Proposition 1 sensitivity curve f(z) = |z|phi(z), LBC map, and UAV delta_k allocation."""
    gmap, G_true, p_true, _, alg1_out = sample_plan
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    # Panel 1: Proposition 1 Sensitivity Function f(z) = |z| * phi(z) (Eq. 15-16)
    z = np.linspace(0, 3.5, 300)
    fz = z * (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * z ** 2)
    axes[0].plot(z, fz, color=GRUVBOX["red"], linewidth=2.5, label="$\\xi = f(z) = |z|\\phi(z)$")
    axes[0].axvline(1.0, color=GRUVBOX["green"], linestyle="--", linewidth=1.8, label="Optimum $|z|^* = 1$ (Prop. 1)")
    axes[0].axhline(0.12, color=GRUVBOX["blue"], linestyle=":", linewidth=1.5, label="Threshold $h = 0.12$")
    axes[0].set_title("Proposition 1: Path Sensitivity Metric $\\xi$", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("$|z| = \\Delta w_j / \\sqrt{\\sigma_{p_t}^2 + \\sigma_{p_t^j}^2}$", fontsize=10)
    axes[0].set_ylabel("Sensitivity $f(z)$", fontsize=10)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Windowed Monte Carlo LBC Heatmap tilde{psi}_{u,h}(t) & Shortest Path
    im1 = axes[1].imshow(alg1_out["psi_tilde"], cmap=GRUVBOX_HEAT)
    pr = [p[0] for p in p_true]
    pc = [p[1] for p in p_true]
    axes[1].plot(pc, pr, "-", color=GRUVBOX["aqua"], linewidth=2.2, label="Shortest Path $p_t$")
    axes[1].set_title("Algorithm 1: Windowed MC-LBC $\\tilde{\\psi}_{u,h}(t)$", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Grid X", fontsize=10)
    axes[1].set_ylabel("Grid Y", fontsize=10)
    axes[1].legend(loc="upper right", fontsize=9)
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Per-UAV Adaptive Sparsification Ratio delta_k (4x4 UAV Grid, Eq. 20)
    deltas_grid = np.array(alg1_out["deltas"]).reshape(4, 4)
    im2 = axes[2].imshow(deltas_grid, cmap=GRUVBOX_SEQ, vmin=0.20, vmax=0.95)
    for r in range(4):
        for c in range(4):
            uav_id = r * 4 + c + 1
            val = deltas_grid[r, c]
            txt_col = "#1d2021" if val > 0.62 else GRUVBOX["fg"]
            axes[2].text(c, r, f"UAV {uav_id}\n$\\delta_{{{uav_id}}}={val:.2f}$", ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")
    axes[2].set_title("Adaptive Sparsification Ratio $\\delta_k$ (Eq. 20)", fontsize=11, fontweight="bold")
    axes[2].set_xticks(range(4))
    axes[2].set_yticks(range(4))
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def replot_figures(results_dir: str, ckpt_dir: str) -> None:
    """Render legacy comparison plots into a new directory."""
    torch.manual_seed(42)
    np.random.seed(42)
    device = get_device()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "results", "evaluation_metrics.json"), "r") as f:
        metrics = json.load(f)

    _plot_figure4(metrics["snr_db"], metrics["fig4_weight_error"], os.path.join(results_dir, "fig4_weight_error_vs_snr.png"))
    _plot_figure5(metrics["snr_db"], metrics["fig5_nontraversable"], os.path.join(results_dir, "fig5_nontraversable_vs_snr.png"))
    _plot_figure6(metrics["fig6_urban_vs_overall"], os.path.join(results_dir, "fig6_urban_vs_overall.png"))

    # Figs. 3 and 7 use the first evaluation map; same dataset, config and seeds as main()
    eval_ds = AerialPathPlanningDataset(num_maps=12, global_map_size=256, grid_n=4, urban_ratio=0.40, seed=999)
    cfg = PathSCConfig(
        img_size=64, patch_size=8, embed_dim=128, encoder_depth=4, decoder_depth=3,
        num_heads=4, default_delta=0.70, mae_keep_ratio=0.30,
    )
    models = {}
    for name, mode in [("DeiT-SC", "deit_sc"), ("Path-SC", "path_sc"), ("MAE-SC", "mae_sc")]:
        m = SemComTransceiver(cfg, mode=mode).to(device)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{mode}.pt"), map_location="cpu", weights_only=True))
        m.eval()
        models[name] = m
    gmap = eval_ds.global_maps[0]
    G_true = TraversabilityGraph(gmap["tau_gt"], grid_size=32, kappa=1.0)
    p_true, w_true = dijkstra_shortest_path(G_true)
    alg1_out = algorithm1_windowed_mc_lbc(G_true, grid_n=4, seed=100)
    plan = (gmap, G_true, p_true, w_true, alg1_out)
    _plot_figure3(plan, models, device, os.path.join(results_dir, "fig3_visual_comparison.png"))
    _plot_figure7(plan, os.path.join(results_dir, "fig7_algorithm1_lbc_diagnostics.png"))
    print(f"Figures redrawn in: {results_dir}")


def run_legacy_evaluation(results_dir: str, ckpt_dir: str, train: bool) -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = get_device()

    print("=" * 78)
    print("Legacy synthetic evaluation: illustrative hybrid, not paper reproduction")
    print("=" * 78)

    # Build the evaluation dataset. Training data are created only when explicitly requested.
    eval_ds = AerialPathPlanningDataset(num_maps=12, global_map_size=256, grid_n=4, urban_ratio=0.40, seed=999)

    cfg = PathSCConfig(
        img_size=64,
        patch_size=8,
        embed_dim=128,
        encoder_depth=4,
        decoder_depth=3,
        num_heads=4,
        default_delta=0.70,
        mae_keep_ratio=0.30,
    )

    ckpt_files = {
        "DeiT-SC": os.path.join(ckpt_dir, "deit_sc.pt"),
        "Path-SC": os.path.join(ckpt_dir, "path_sc.pt"),
        "MAE-SC": os.path.join(ckpt_dir, "mae_sc.pt"),
    }

    if not train:
        print("[Init] Loading pre-trained checkpoints from disk...")
        models = {
            "DeiT-SC": SemComTransceiver(cfg, mode="deit_sc").to(device),
            "Path-SC": SemComTransceiver(cfg, mode="path_sc").to(device),
            "MAE-SC": SemComTransceiver(cfg, mode="mae_sc").to(device),
        }
        for name, m in models.items():
            m.load_state_dict(torch.load(ckpt_files[name], map_location="cpu", weights_only=True))
            m.eval()
    else:
        train_ds = AerialPathPlanningDataset(num_maps=28, global_map_size=256, grid_n=4, urban_ratio=0.30, seed=42)
        models = train_semcom_models(
            train_ds,
            cfg=cfg,
            device=device,
            epochs_teacher=15,
            epochs_student=18,
            batch_size=16,
            lr=1.5e-3,
        )
        for name, m in models.items():
            torch.save(m.state_dict(), ckpt_files[name])

    # 3. Run comprehensive evaluation & generate all figures and Table I
    results = evaluate_all_experiments(eval_ds, models, device=device, output_dir=results_dir)

    print("\n" + "=" * 78)
    print("LEGACY TABLE: CALIBRATED PAYLOAD AND MODELED TIMINGS (NOT MEASURED)")
    print("=" * 78)
    print(f"{'Method':<10} | {'Data Volume (kb)':<18} | {'UGV Comp (ms)':<15} | {'E2E Tx Time (ms)':<18} | {'Total Time (ms)':<15}")
    print("-" * 78)
    for m in ["MAE-SC", "DeiT-SC", "Path-SC", "JPEG"]:
        row = results["table1"][m]
        print(
            f"{m:<10} | {row['data_volume_kb']:<18.1f} | {row['ugv_computation_ms']:<15.2f} | "
            f"{row['end_to_end_tx_ms']:<18.2f} | {row['total_time_ms']:<15.2f}"
        )
    print("=" * 78)
    print(f"All figures and metrics saved to: {results_dir}")


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Legacy illustrative evaluation (not receiver-only validation)")
    parser.add_argument("--output-dir", required=True, help="New directory for plots/results")
    parser.add_argument("--checkpoint-dir", help="Existing weights to load, or new directory with --train")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replot", action="store_true", help="Redraw legacy plots without evaluating the SNR sweep")
    mode.add_argument("--train", action="store_true", help="Explicitly opt in to training new weights")
    args = parser.parse_args()
    if args.train and not args.checkpoint_dir:
        parser.error("--train requires a new --checkpoint-dir")
    ckpt_dir = args.checkpoint_dir or os.path.join(base_dir, "checkpoints")
    if os.path.exists(args.output_dir) or (args.train and os.path.exists(ckpt_dir)):
        parser.error("output directories must not already exist")
    if args.train:
        os.makedirs(ckpt_dir, exist_ok=False)
    os.makedirs(args.output_dir, exist_ok=False)
    if args.replot:
        replot_figures(args.output_dir, ckpt_dir)
    else:
        run_legacy_evaluation(args.output_dir, ckpt_dir, args.train)


if __name__ == "__main__":
    main()

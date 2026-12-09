"""Small, receiver-only synthetic experiments; never trains or overwrites artifacts."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
import PIL
import scipy
import torch

from dataset import CLASS_TRAVERSABILITY, generate_aerial_scene, rgb_to_traversability
from graph_planning import TraversabilityGraph, algorithm1_windowed_mc_lbc, dijkstra_shortest_path
from models import PathSCConfig, SemComTransceiver
from train_and_evaluate import transmit_global_map

ROOT = Path(__file__).resolve().parent
CHANNELS = ('AWGN', 'Rayleigh')
BIOMES = ('urban', 'rural')
MODES = {'DeiT-SC': 'deit_sc', 'Path-SC': 'path_sc', 'MAE-SC': 'mae_sc'}


def load_models(cfg, device):
    models, manifest = {}, {}
    for name, mode in MODES.items():
        path = ROOT / 'checkpoints' / f'{mode}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = SemComTransceiver(cfg, mode=mode)
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(tensor).all() for tensor in state.values()):
            raise ValueError(f'Nonfinite parameters in {path}')
        models[name] = model.eval().to(device)
        manifest[name] = dict(file=f'checkpoints/{path.name}', sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              tensors=len(state), elements=sum(t.numel() for t in state.values()))
    return models, manifest


def matched_uniform(deltas, tokens, seed):
    """Match total rounded token count; allocate remainder independently of scene content."""
    count = sum(max(1, min(tokens, round(delta * tokens))) for delta in deltas)
    base, remainder = divmod(count, len(deltas))
    indices = np.random.default_rng(seed).permutation(len(deltas))[:remainder]
    allocation = np.full(len(deltas), base)
    allocation[indices] += 1
    return (allocation / tokens).tolist()


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('grid_n', 'biome', 'woodland_threshold_offset', 'channel', 'snr_db', 'policy'))
        groups.setdefault(key, []).append(row)
    fields = ('psnr_db', 'mse', 'path_regret', 'obstacle_vertices', 'path_exact_match', 'payload_bits',
              'codec_wall_ms', 'received_graph_plan_wall_ms')
    summaries = []
    for key, items in groups.items():
        metrics = {}
        for field in fields:
            sample = [row[field] for row in items]
            metrics[field] = dict(mean=statistics.mean(sample), sd=statistics.stdev(sample) if len(sample) > 1 else None)
        summaries.append(dict(group=key, n=len(items), metrics=metrics))
    return summaries


def run(seeds, snrs, grid_sizes, density_offsets, device):
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    cfg = PathSCConfig()
    models, manifest = load_models(cfg, device)
    rows, scenes = [], []
    tokens = (cfg.img_size // cfg.patch_size) ** 2
    class_tau = np.array([CLASS_TRAVERSABILITY[i] for i in range(len(CLASS_TRAVERSABILITY))], dtype=np.float32)
    for grid_n, biome, offset, seed in product(grid_sizes, BIOMES, density_offsets, seeds):
        rgb, labels, _ = generate_aerial_scene(cfg.img_size * grid_n, biome, seed, woodland_threshold_offset=offset)
        true_graph = TraversabilityGraph(class_tau[labels], grid_size=32)
        reference, min_cost = dijkstra_shortest_path(true_graph)
        t0 = time.perf_counter()
        # Oracle: the allocator gets current synthetic labels, not a receiver estimate or a temporal prior.
        adaptive = algorithm1_windowed_mc_lbc(true_graph, grid_n=grid_n, seed=seed)['deltas']
        lbc_ms = (time.perf_counter() - t0) * 1000
        uniform = matched_uniform(adaptive, tokens, seed)
        scene = dict(grid_n=grid_n, biome=biome, woodland_threshold_offset=offset, seed=seed,
                     map_size=cfg.img_size * grid_n, obstacle_pixel_fraction=float(np.mean(class_tau[labels] < .55)),
                     obstacle_grid_fraction=float(np.mean(true_graph.tau < .55)), reference_cost=min_cost,
                     reference_obstacle_vertices=true_graph.count_non_traversable_steps(reference))
        scenes.append(dict(scene, lbc_wall_ms=lbc_ms, adaptive_ratios=adaptive, matched_ratios=uniform))
        policies = [('oracle_adaptive', 'Path-SC', adaptive), ('matched_uniform', 'Path-SC', uniform),
                    ('fixed_0.30', 'Path-SC', [.30] * grid_n**2), ('fixed_0.70', 'Path-SC', [.70] * grid_n**2),
                    ('full_tokens', 'DeiT-SC', None), ('random_0.30', 'MAE-SC', None), ('jpeg_proxy', 'JPEG', None)]
        for (ch_id, channel), snr in product(enumerate(CHANNELS), snrs):
            channel_seed = seed + 2**32 * (ch_id + 1)
            expected_budget = None
            for policy, method, deltas in policies:
                t0 = time.perf_counter()
                masks = []
                reconstruction, bits, _ = transmit_global_map(rgb, method, models, device, snr, channel, deltas, grid_n,
                                                               channel_seed, receiver_only=True, token_masks=masks)
                codec_ms = (time.perf_counter() - t0) * 1000
                if policy == 'oracle_adaptive':
                    expected_budget = bits
                if policy == 'matched_uniform' and bits != expected_budget:
                    raise RuntimeError('Adaptive/uniform token budgets differ')
                t0 = time.perf_counter()
                received_graph = TraversabilityGraph(rgb_to_traversability(reconstruction), grid_size=32)
                path, _ = dijkstra_shortest_path(received_graph)
                plan_ms = (time.perf_counter() - t0) * 1000
                regret = true_graph.path_total_weight(path) - min_cost
                if regret < -1e-8:
                    raise RuntimeError('Reference path is not optimal')
                mse = float(np.mean((reconstruction - rgb) ** 2))
                rows.append(dict(scene, policy=policy, method=method, channel=channel, snr_db=snr,
                                 channel_seed=channel_seed, path_regret=max(regret, 0.0), path_exact_match=path == reference,
                                 obstacle_vertices=true_graph.count_non_traversable_steps(path),
                                 path_vertices=len(path), mse=mse, psnr_db=-10 * np.log10(max(mse, 1e-12)),
                                 payload_bits=int(bits), keep_counts=[int(np.count_nonzero(m)) for m in masks],
                                 reconstruction_sha256=hashlib.sha256(reconstruction.tobytes()).hexdigest(),
                                 codec_wall_ms=codec_ms, received_graph_plan_wall_ms=plan_ms))
    science_rows = [{k: v for k, v in row.items() if not k.endswith('_wall_ms')} for row in rows]
    scientific_hash = hashlib.sha256(json.dumps(science_rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
    cpu = platform.processor()
    if platform.system() == 'Darwin':
        cpu = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip() or cpu
    return dict(schema_version=1, provenance='synthetic receiver-only experiment; not paper reproduction',
                started_utc=started_at, model=asdict(cfg), checkpoints=manifest,
                config=dict(seeds=seeds, snrs_db=snrs, grid_sizes=grid_sizes, density_offsets=density_offsets,
                            channels=CHANNELS, biomes=BIOMES, planning_grid=32, lbc_defaults=True, jpeg_quality=85),
                runtime=dict(device=str(device), hardware=cpu, platform=platform.platform(), python=platform.python_version(),
                             torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__, pillow=PIL.__version__,
                             torch_threads=torch.get_num_threads(), elapsed_seconds=time.perf_counter() - start),
                scientific_sha256=scientific_hash, scenes=scenes, trials=rows, summary=summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New JSON file (must not exist)')
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'), default='cpu')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 999])
    parser.add_argument('--snrs', type=float, nargs='+', default=[0, 12])
    parser.add_argument('--grid-sizes', type=int, nargs='+', default=[2])
    parser.add_argument('--density-offsets', type=float, nargs='+', default=[0.0])
    opts = parser.parse_args()
    if opts.output.exists():
        parser.error('output already exists')
    if not all(0 <= s <= 2**32 - 1 for s in opts.seeds) or not all(0 <= x <= 21 for x in opts.snrs):
        parser.error('expected unsigned 32-bit seeds and SNR in [0, 21]')
    if not set(opts.grid_sizes) <= {2, 4} or not all(-.3 <= x <= .3 for x in opts.density_offsets):
        parser.error('expected UAV grid widths of 2 or 4 and woodland offsets in [-0.3, 0.3]')
    for choices in (opts.seeds, opts.snrs, opts.grid_sizes, opts.density_offsets):
        if len(choices) != len(set(choices)):
            parser.error('factor levels must not contain duplicates')
    if ((opts.device == 'mps' and not torch.backends.mps.is_available())
            or (opts.device == 'cuda' and not torch.cuda.is_available())):
        parser.error(f'{opts.device} unavailable')
    torch.set_num_threads(1)
    result = run(opts.seeds, opts.snrs, opts.grid_sizes, opts.density_offsets, torch.device(opts.device))
    with opts.output.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(f'{len(result["trials"])} trials in {result["runtime"]["elapsed_seconds"]:.2f}s: {opts.output}')
    print(f'Scientific SHA-256: {result["scientific_sha256"]}')


if __name__ == '__main__':
    main()

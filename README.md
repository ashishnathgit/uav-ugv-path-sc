# Path-SC: UAV/UGV Cooperative Path Planning 🛩️

An unofficial PyTorch research prototype inspired by Fangzhou Zhao et al., *Adaptive Semantic Communication for UAV/UGV Cooperative Path Planning*, IEEE Transactions on Vehicular Technology 75(7), 14356–14367 (2026). [Journal record](https://doi.org/10.1109/TVT.2026.3653997) · [Author preprint](https://arxiv.org/abs/2510.06901v2).

**Not a reproduction of the paper's results.** This repository has an illustrative dashboard and a separate receiver-only synthetic evaluation. The legacy dashboard mixes original sender pixels into neural reconstructions, reports calibrated payloads and modeled link latency, and uses heuristic path scores. Those artifacts are preserved for inspection, not for claiming research performance.

[Paper-to-code traceability](docs/paper-traceability.md) · [Validation report, findings and limitations](docs/research-validation.md)

## Quick start

Use an existing environment or create one with a Python version supported by PyTorch on your machine (3.11 recommended for a fresh environment). The audit used Python 3.9.6 with PyTorch 2.8.0 on Apple Silicon; full versions are in the report and result manifests.

```sh
python3 -m venv .venv    # skip if the project environment already works
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python server.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/). Use `PORT=9000` to select another port. The server requires the three committed checkpoints and does not train. The dashboard provides UAV allocation, token masks, reconstructed maps, animated routes, and downloadable live metrics. Link a scenario with `?biome=rural&channel=Rayleigh&snr=3&uav=9&seed=7`. Valid inputs: urban/rural, AWGN/Rayleigh, SNR 0–21 dB, UAV index 0–15, unsigned 32-bit map seed. `ugv_at` can set the initial paused playback position.

![Historical dashboard screenshot](docs/gui_simulator.png)

## Run the synthetic validation

```sh
# Lightweight defaults (4 UAVs, two biomes, two seeds, two SNRs, two channels)
.venv/bin/python validate_research.py --device cpu --output validation-smoke.json

# Configuration used for the committed CPU validation
.venv/bin/python validate_research.py --device cpu --grid-sizes 2 4 --density-offsets -0.12 0.12 --output validation-cpu-local.json
```

Use `--device mps` to repeat on a supported Mac. The command requires a new output path, does not train, and records per-trial results, hashes, hardware, configuration, timings and descriptive statistics. See the committed [CPU](results/validation_cpu.json) and [MPS](results/validation_mps.json) runs. The validation avoids the legacy sender-pixel blend but still uses simplified checkpoints, oracle-guided allocation, a heuristic JPEG baseline and simulated channels. No physical latency or fair radio-rate comparison is claimed.

The historical plot command can redraw into a new directory without running the SNR sweep: `.venv/bin/python train_and_evaluate.py --replot --output-dir legacy-replot`. Legacy evaluation and optional training are available via `--help`; training is opt-in and requires a separate, new checkpoint directory. Do not replace the bundled checkpoints or archives when testing.

## Architecture and artifacts

- `dataset.py`: procedural scenes, semantic masks, palette-based traversability and UAV tiling. Real image loading is optional and unvalidated; LandCover.ai is not bundled.
- `graph_planning.py`: weighted grid, Dijkstra, and a perturbed-path windowed allocator inspired by MC-LBC. Not the paper's exact sampler.
- `models.py`, `wireless_channel.py`: dense ViT-style transceivers with token masks, AWGN/Rayleigh simulation and a JPEG image-domain impairment proxy. No packed semantic datastream or physical link.
- `train_and_evaluate.py`, `validate_research.py`: legacy experiment/figure code and independent receiver-only validation entry point.
- `server.py`, `static/index.html`: local dashboard and API; payload and latency estimates are labeled separately from measured simulation wall time.
- `checkpoints/`: compatible local weight files with incomplete training provenance. `results/`: legacy figures/aggregates and audited synthetic trials.

Cite the paper for the underlying method. This prototype is not affiliated with the authors.

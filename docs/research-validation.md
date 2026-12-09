# Research validation report

## Verdict and provenance

The repository is an executable, small-scale **research prototype**, not a validated reproduction of Zhao et al. The authors' results were read from [arXiv v2](https://arxiv.org/html/2510.06901v2); for example, Table I reports Path-SC 563.2 kb and 107.30 ms total at 10 MHz. These are author-reported, not measured here. See the [equation-level audit](paper-traceability.md) for discrepancies.

| Evidence | Source | Interpretation |
|---|---|---|
| Author results | Preprint §VI (only the `Paper Reported` payload column in the dashboard) | Reference, not a local experiment. |
| Legacy synthetic archive | `results/evaluation_metrics.json`, `results/fig*.png`, in Git since `36eb230` | Aggregate values consistent with the legacy evaluator's custom metrics. Original run manifest and per-trial rows absent; not rerun here and not independently verified. Figures are preserved as-is. `docs/gui_simulator.png` is a historical screenshot. |
| Live demo | `server.py` endpoint `/api/simulate` | Scene, allocation, mask, reconstruction, paths, heuristic score, obstacle counts and PSNR calculated per request. Neural reconstructions mix 85% original pixels into kept patches and a blurred sender image into dropped patches; additional noise is method-dependent. Clean reference graph inferred from clean RGB. Original payload is a constant (1843.2 kb), original PSNR a sentinel. Payloads calibrated; UGV time constants (32.75 / 58.92 ms); Tx/total modeled. Only `sim_wall_ms` is timed. |
| Static dashboard benchmark tab | `static/index.html`, archived PNGs | Hardcoded legacy Table I-style rows and author payload column; figures served from disk. `/api/metrics` returns the archived JSON, not a fresh run. Live JSON export excludes PNGs and includes the scenario and numerical provenance. |
| New experiments | [`validation_cpu.json`](../results/validation_cpu.json), [`validation_mps.json`](../results/validation_mps.json) | Actual receiver-only synthetic inference and planning, using simplified models and a JPEG proxy. JPEG bytes recorded; neural payload estimated. Host runtime timed; no over-the-air latency measured. |

**Checkpoints.** Strict state-dict loads with the 64-pixel/4-encoder/3-decoder configuration, 123 finite tensors and 1,037,175 stored elements per file; all three modes ran on CPU and MPS. SHA-256 hashes are in both manifests and the live API. Tensor schemas coincide across modes (so strict loading alone cannot detect mislabeled checkpoints). Tensors differ between files, but the files contain weights only, without training command/config, seeds, data splits, logs, optimizer state, author provenance, or independent evidence of convergence. Code describes a local teacher/student recipe; the shipped weights' exact training history is unknown. The server now fails rather than silently substituting random weights if a file is missing.

## Pipeline

1. `dataset.py` makes textured RGB scenes and exact *synthetic* class masks from woodland noise, water, roads and buildings. It splits the scene into non-overlapping equal UAV views. There is no flight, pose, camera, timing or fusion uncertainty model.
2. `graph_planning.py` pools traversability to a weighted 32×32 graph. Heap-based Dijkstra gives the reference path. Windowed perturbed-path sampling produces regional importance for the Path-SC keep ratios. Current/prior are the same map in these runs; no temporal feedback or long-lived offline cache.
3. `models.py` projects patches to ViT tokens, scores and masks them, and applies a simulated latent channel (`wireless_channel.py`). The decoder fills token locations with learned mask embeddings and predicts patches; the JPEG proxy instead decodes an intact JPEG and corrupts the resulting pixels. `transmit_global_map` stitches the tiles. Receiver-only mode does not use sender pixels in the reconstruction; the dashboard deliberately retains its illustrative hybrid mode.
4. The UGV estimates traversability from the stitched RGB, builds a second graph, and computes a candidate path with Dijkstra. Validation scores both paths on the same label-derived reference graph. Obstacles are costly, not forbidden. Exact equality is a strict diagnostic; two distinct equal-cost routes need not be errors. Obstacle vertices include endpoints and are not physical collisions.

## Runs and measured results

Apple M5 Pro, macOS 27.2.1 arm64, Python 3.9.6, PyTorch 2.8.0, NumPy 2.0.2, SciPy 1.13.1, Pillow 11.3.0, one Torch CPU thread. A 28-trial CPU pilot completed in 0.93 s. Each recorded device run has **448 trials**: seeds 42/999, urban/rural, woodland offsets ±0.12, 4/16 UAVs, 0/12 dB, AWGN/Rayleigh, seven policies. Across the two offset levels mean labeled obstacle coverage was 39.7% and 13.7%. Larger UAV grids also increase map resolution (128→256 pixels per side with fixed 64-pixel tiles), so this is not a controlled causal estimate of swarm size. Both sizes use a 32×32 graph. The allocation experiment is oracle-guided: the allocator gets the current label-derived map, only for deciding keep counts.

CPU descriptive means for 64 rows per policy (**not 64 independent maps**):

| Policy | Path cost regret ↓ | Obstacle vertices ↓ | PSNR (dB) ↑ | Payload kb* |
|---|---:|---:|---:|---:|
| Path-SC oracle adaptive | 11.180 | 0.766 | 18.718 | 1517.696 |
| Path-SC matched near-uniform | 11.221 | 0.812 | 18.807 | 1517.696 |
| Path-SC fixed 30% | 40.519 | 1.812 | 16.216 | 778.880 |
| Path-SC fixed 70% | 10.899 | 0.719 | 19.797 | 1843.840 |
| DeiT-SC full tokens | 2.334 | 0.234 | 21.202 | 2621.440 |
| MAE-SC random 30% | 88.520 | 3.297 | 16.276 | 778.880 |
| JPEG impairment proxy | 23.964 | 0.688 | 11.920 | 152.426 |

\* Neural: `retained_tokens × embedding_dim × 32` plus one bit per patch for sparse-method positions (no headers, quantization, coding or framing; no actual wire serialization). JPEG: encoded stream bytes × 8 before the pixel-domain impairment. These aren't comparable radio budgets. No real or simulated network latency is inferred from these values. PSNR is `−10 log10(MSE)` for RGB in [0, 1], with a `1e−12` floor.

Adaptive vs matched uniform: CPU regret lower in **39**, equal in **8**, higher in **17** paired cases (mean difference **−0.042**); MPS **38/8/18**, mean **−0.028**. Uniform's mean PSNR was slightly higher. This does not establish an allocation benefit; there are only two map seeds per condition, shared across channel/SNR/policy (and generator variations). JSON contains per-condition means and sample SD (`n=2`); no inferential CI is justified. For larger trials use paired, seed-level bootstrap intervals or a block analysis, not iid pooling of all rows.

**Timing and repeatability.** CPU 12.48 s, MPS 25.62 s (repeat: 12.47 / 24.04 s). Median neural map codec wall time for 4/16 UAVs was 6.45/25.43 ms on CPU and 18.86/72.45 ms on MPS for this serial batch-one harness, including transfers and stitching. LBC median by grid size was 258/264 ms on CPU (offline work included). Small workloads, CPU-generated random tensors and per-tile transfers limit MPS throughput; order, warm-up and hardware are not controlled for performance claims. Both devices reproduced their own non-timing SHA-256 across runs; CPU/MPS were **not** bitwise identical. The digests include per-reconstruction hashes and exclude runtimes. CUDA not tested.

## Server and engineering validation

- `ConnectionResetError` (`ECONNRESET`, errno 54 on macOS) indicates a peer reset. Reload, cancellation, or tab closure during an approximately 1.4 MB JSON response can cause it. No original traceback or client/network logs were available, so the specific trigger and call site are unconfirmed; concurrency alone does not prove a reset. The response handler catches reset/broken-pipe during JSON headers/writes and static serving, not around inference or serialization. Unrelated I/O errors propagate. Unit tests inject response failures, and loopback HTTP tests cover static/API responses, validation, overlapping requests and slot release.
- One simulation per server instance in the normal single-server deployment; overlapping API requests get 503 and metrics/static requests remain available. Browser controls coalesce changes rather than start concurrent work. No simulation cache: large results, unmeasured cache hit rate and risk of stale provenance. A canceled request can still finish inference. Pre-response socket errors are not diagnosed by the response handler.
- Inference uses local random streams, and the mask displayed belongs to the actual reconstructed tile. Replaced a short BLAS product with an elementwise weighted reduction (eliminated the observed NumPy invalid/overflow/divide warnings). Invalid graph geometry/endpoints now fail explicitly. Legacy Fig. 5's soft metric now compares pooled grids rather than mixing pixel and grid coordinates when regenerated. Legacy plotting and training require fresh output directories; training is opt-in.
- Existing unit tests plus the added channel, reconstruction, allocation, graph and HTTP tests passed. Live MPS HTTP checks loaded the page, served the recorded JSON, and produced identical API responses for the same scenario excluding timing (808 ms cold, 550 ms following on this host). JS passed `node --check`; no automated browser rendering test was run.

## Reproduce without training or downloads

Run from the project root with the existing virtual environment; output files must be new. Repeat a command with a different output name and compare `scientific_sha256` within the same dependency/backend environment.

```sh
.venv/bin/python -m pytest -q
.venv/bin/python validate_research.py --device cpu --grid-sizes 2 4 --density-offsets -0.12 0.12 --output validation-cpu-local.json
.venv/bin/python validate_research.py --device mps --grid-sizes 2 4 --density-offsets -0.12 0.12 --output validation-mps-local.json
.venv/bin/python server.py   # http://127.0.0.1:8765
```

## Next research gates

1. Run paired ablations for fixed, matched uniform, learned and random token ranking (with/without image salience), and test oracle vs previous receiver-map allocation. Separate scene and channel seeds; vary geometry without also changing map resolution. Increase independent map seeds and repeats before making significance claims.
2. Implement and test the actual inverse-cost self-avoiding sampler and temporal LBC window against an enumerated small-graph reference. Clarify v2's derivative, KL direction/ratio loss, the evaluation weight convention, and how the reference threshold and sampling budget were chosen before claiming fidelity.
3. Implement true sparse attention/packing, explicit mask signaling, quantization and comparable modulation/FEC/channel models for all codecs. Report serialized bytes, physical rate assumptions and separate encode, decode, planning and airtime. Test obstacle-constrained routes and calibrated traversability beyond palette-derived labels.
4. Obtain the journal text, author configs/checkpoints or independently documented training, and spatially held-out real orthophotos with obstacle labels. No expensive training or large dataset download was performed.

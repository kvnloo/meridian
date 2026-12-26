# MERIDIAN (meridian-embed 0.23.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![CI](https://github.com/openevidence/meridian/actions/workflows/ci.yml/badge.svg)](https://github.com/openevidence/meridian/actions/workflows/ci.yml)

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**MERIDIAN** is a zero-tuning-knob manifold embedding library for tabular and single-cell data. It preserves local neighborhoods, unrolls curved manifolds without distorting flat clouds, and supports zero-drift out-of-sample `transform()` and streaming `partial_fit()` from small tables up to tens of millions of cells.

In **0.23.0**, multi-scale local-rank ascent and rest-calibrated out-of-sample placement lift Recall@1 by **+15 to +29 pp** across Open-20 (1.20× faster), Suite-71 (1.13× faster), and million-cell atlases (+12–18% wall), cut 250k Gaussian duplicate collisions **2,079/4,456 → 0**, lift real single-cell frozen `partial_fit()` on 10/10 splits, cut wide-D VRAM 2.2×–3.7×, and keep 0.0 CPU determinism.

![MERIDIAN 0.23.0 local neighbor order, out-of-sample duplicate elimination, and real single-cell frozen partial_fit gains](docs/meridian-v023-local-order-oos.png)

*Paired NVIDIA L4 runs (0.22.1 vs. 0.23.0): Recall@1 rises +14.8 to +29.5 pp across Open-20 (0 duplicates), Suite-71, and million-cell atlases; 250k Gaussian collisions drop 2,079/4,456 → 0 (radial KS 3.76× lower, 2.40× faster); real single-cell frozen `partial_fit()` wins 10/10 splits while wide-feature `transform()` VRAM drops 2.2×–3.7×.*

In **0.22.1**, CPU `fit()`, `transform()`, `transform_with_diagnostics()`, and `partial_fit()` became bit-identical across thread counts (T = 1, 4, and 8; 0.0 max diff on 15/15 2-D and 3-D sets plus 585k Lung T=4/8).

In **0.22.0**, custom full-row CUDA operators sped up warm H100 atlases and extreme-edge runs 1.35×–3.58×, cut half-precision GPU VRAM up to 47%, and added host-backed GPU streaming past resident VRAM.

![MERIDIAN 0.22.0 full-atlas GPU speedup, VRAM reduction, and 17.77M zero-fallback streaming](docs/meridian-v022-speed-vram.png)

*Paired NVIDIA H100 and L4 runs (0.21.0 vs. 0.22.0): warm H100 atlases run 1.35×–1.77× faster, 14.27M × 307 f16-exact drops 214.0 → 71.7 s (2.99×) at 17.86 GiB VRAM (vs. 33.59 GiB), 11M × 8 k = 50 drops 197.8 → 55.3 s (3.58×), and 17.77M Census cells stay full-row on one 24 GB L4 (0.0500 → 0.1582 exact Recall@15, 3.16×).*

![MERIDIAN 0.21.0 unified one-law 8-core CPU maps across four large atlases](docs/meridian-one-law-cpu.png)

*Unified one-law 8-core CPU maps (introduced in 0.21.0, preserved in 0.22.0 across all four large atlases).*

![MERIDIAN 0.21.0 long-group integrity across 100k synthetic maps](docs/meridian-one-law-long-groups.png)

*Long-group integrity across 10 synthetic shapes × 3 seeds (30 fits): 0/30 cuts on both GPU and CPU preserved in 0.22.0.*

![MERIDIAN 0.20.0 exact CUDA list-search speedup across large atlases and wide features](docs/meridian-v020-transform-speed.png)

*Exact CUDA `transform()` list-search speedup (introduced in 0.20.0, preserved bit-for-bit in 0.22.0 with 0.0 max coordinate diff on NVIDIA L4).*

![MERIDIAN 0.19.0 every-row transform() neighbor recall across atlases and 91 open datasets](docs/meridian-new-cells.png)

*Every-row `transform()` neighbor recall across atlases and 91 open datasets (0.22.0 achieves 0.4916 Recall@15 and 0.9144 Trust@15).*

![MERIDIAN 0.18.0 full-row CUDA megascale comparison](docs/meridian-v018-real-maps.png)

*Full-row CUDA maps across 585k lung, 1.26M immune, 1.3M mouse brain, and 14.27M 607-species atlases.*

## What Changed in 0.23.0 (Multi-Scale Local Order, Collision-Free Out-of-Sample & Faster Frozen `partial_fit()`)

- **Multi-scale local-rank ascent (`_ranks.py`, `_map_tree.py`):** Raises neighbor recall across scales 1 to 4k with a 0.001 entropy push and one-sided room hold. Open-20 (3 seeds) Recall@1 jumps 0.4962 → **0.7909** (+29.5 pp, 20/20 up), Recall@15 rises 0.6320 → **0.6550** (20/20 up), wall drops 1.20×; Suite-71 improves all 6 metrics.
- **Collision-free `transform()` & frozen `partial_fit()` (`_place.py`, `_relax.py`):** Hub-weighted beta-recall placement and James-Stein rest calibration eliminate 250k Gaussian duplicates (**2,079 → 0** in `transform()`, **4,456 → 0** in frozen `partial_fit()`), restore spread (0.6978 → **0.9029**), cut radial KS 3.76× (0.3241 → **0.0862**), and run 2.40× faster.
- **Real single-cell splits & wide-D VRAM (`_apart.py`):** Across 10 random and unseen-class biological splits, frozen `partial_fit()` wins 10/10 splits (+3.6 pp within-batch R@15, +29.7 pp union R@1, 0.0 reference drift, 0 duplicates). In-place wide-feature scanning cuts `transform()` VRAM 3.65× at D = 1024 and 2.21× at D = 4096.
- **Precision hardening & preserved 0.0 CPU determinism:** Fixes extreme 1e20 batch-outlier NaNs in `_place.py` (0/150 NaNs on CPU and CUDA), 1-ULP within-batch search losses, float64 OOD diagnostic rounding (`ood.py`), and disconnected `metric="precomputed"` CPU reductions (0.0 across T = 1, 4, and 8).

| Paired L4 Benchmark (0.22.1 → 0.23.0) | Top-1 Recall | Recall@15 | Trust@15 / Spread | Global Sp / KS | Wall (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **Open-20 (20 sets, 3 seeds)** | 0.4962 → **0.7909** | 0.6320 → **0.6550** | 0.9824 → **0.9825** | 0.7881 → 0.7854 | 1.532 → **1.275** | 198.5 → **194.0** |
| **Suite-71 (71 sets, 3 seeds)** | 0.4152 → **0.6927** | 0.4834 → **0.4945** | 0.9223 → **0.9236** | 0.7631 → **0.7637** | 1.609 → **1.429** | 379.7 → **378.8** |
| **Real Single-Cell Frozen Updates (10 splits)** | 0.2482 → **0.5452** | 0.3834 → **0.4189** | 0.8435 → **0.8450** (Pur) | 0.3874 → **0.4212** (Uni) | 1.010 → **0.769** | 280.7 → **256.4** |
| **585k Human Lung (30-D, L4, 1 seed)** | 0.2893 → **0.5287** | 0.2776 → **0.2802** | 0.9713 → **0.9715** (T3k) | 0.6674 → **0.6709** | 8.28 → 9.38 | — |
| **1.26M Human Immune (50-D, L4, 1 seed)** | 0.1433 → **0.2910** | 0.1273 → **0.1276** | 0.9547 → **0.9557** (T3k) | 0.9039 → 0.9026 | 19.76 → 23.25 | — |
| **1.3M Mouse Brain (50-D, L4, 1 seed)** | 0.2270 → **0.4380** | 0.2107 → **0.2132** | 0.9587 → 0.9586 (T3k) | 0.9274 → **0.9277** | 20.31 → 22.80 | — |
| **250k/250k 50-D Gaussian Frozen Update** | dups 4456 → **0** | tfm dups 2079 → **0** | 0.6978 → **0.9029** (Std) | 0.3241 → **0.0862** (KS) | 12.29 → **5.13** | 1211.4 → **1056.3** |
| **Wide-D Transform (12k/4k, D=1024 / 4096)** | — | — | — | — | 0.260 → **0.235** (4096) | 557.7 → **152.6** / 1302.1 → **590.4** |

*Honest trade-offs: Open-20 Global Spearman shifts slightly (0.7881 → 0.7854, Centroid Spearman 0.8720 → 0.8684, DEMaP 0.7039 → 0.7031), million-cell L4 single-fit time adds 12–18% for the multi-scale local-rank pass, and all 5 null classes pass with 0 false unrolls.*

## What Changed in 0.22.1 (Exact CPU Thread Determinism & Defensive Numba Guard)

- **Exact CPU thread-count determinism (T = 1, 4, and 8):** Thread-independent Numba matmul, pure-Numba float64 linear algebra, IEEE-754 `.sqrt().sqrt()`, deterministic CPU reductions, and workers=1 CPU FFT eliminate BLAS/OpenMP drift across 2-D and 3-D `fit()`, `transform()`, diagnostics, and `partial_fit()` (0.0 max diff on 15/15 sets up to 100k rows plus 585k Lung T=4/8).
- **Defensive 3-D Numba parallel-runtime guard:** `_cpu.py` adds `_init_parallel_runtime_cpu()` matching `_kernels_cpu.py` as a defensive guard on `numba==0.60.0` (verified 9/9 across default, omp, and workqueue; 3-D warm-cache also passed on 0.22.0 and `numba==0.61.0` passes 3/3).
- **CUDA unchanged:** All CUDA execution paths remain identical to 0.22.0 (0-byte peak VRAM delta on 2-D flat, Swiss roll, and 20k L4 runs; paired Swiss roll pairwise Spearman 0.999995, 3-D 0.9997).

| CPU Benchmark (8 vCPU, Paired 0.22.0 → 0.22.1) | Max Diff (T=1/4/8) | Recall@15 | Trust@15 / @3k | Global Sp | Wall (s) | Host RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **COIL-20 PCA-50 (3 seeds)** | 2.60 → **0.0** | 0.8218 → **0.8219** | 0.9937 → **0.9939** | 0.8378 → 0.8373 | 1.113 → **1.086** | 4222 → 4223 |
| **Digits (3 seeds)** | — | 0.5915 → 0.5915 | 0.9888 → 0.9888 | 0.6508 → 0.6508 | 1.137 → 1.210 | 4532 → 4532 |
| **Swiss Roll 4k (3 seeds)** | 13.24 → **0.0** (5k) | 0.8942 → **0.8943** | 0.9997 → 0.9997 | 0.3753 → 0.3754 | 1.273 → 1.584 | 3655 → 3659 |
| **PBMC 3k / PBMC 10k / 20k / 100k** | 1.4 / 138.8 / 340.8 / 322.8 → **0.0** | — | — | — | — | — |
| **3-D (2k / 3k / 5k / joint partial_fit)** | 29.9 / 59.2 / 6.3 / 0.86 → **0.0** | — | — | — | — | — |
| **585k Human Lung (30-D, 1 seed)** | 2644.6 → **0.0** (T=4/8) | 0.2814 → 0.2800 | 0.9697 → **0.9711** | 0.6809 → 0.6808 | 119.2 → 125.5 | 5779 → **5702** |

*All 5 CPU null classes pass with 0 false unrolls across depth, row/column shuffle, 5-seed stability, bidirectional role-swap (0.0 drift), and structureless Gaussian/disc controls at 5k, 20k, and 40k rows.*

## Highlights in 0.22.0

- **1.35×–3.58× faster warm H100 atlases & extreme edge counts:** A two-grid C⁵ compact-support Cauchy repulsion solver with 8th-order Padé differentiation, 64-bit edge packing, and a roofline-aware int8-MMA / cuBLAS neighbor screen accelerate large H100 fits while matching 0.21.0 quality.
- **Host-backed GPU streaming past resident VRAM:** When data exceeds GPU VRAM but host RAM fits, MERIDIAN streams pinned tables onto the GPU (`fit_route_["streamed"] = True`) in `fit()` and joint `partial_fit()`. On one 24 GB L4 with 17.77M Census cells, exact float64 Recall@15 jumps **3.16×** (0.0500 → **0.1582**) and Trust@3k rises 0.9819 → **0.9942**.
- **1.88× lower GPU VRAM on float16-exact inputs & faster wide matrices:** Lossless affine half-precision row packing cuts 14.27M × 307 GPU VRAM **33.59 → 17.86 GiB** (reserved 39.12 → 26.63 GiB), while roofline dispatch speeds up wide synthetic matrices 1.36×–1.61× (10k × 36,601: 8.85 → **6.38 s**, VRAM 9.70 → **6.83 GiB**).
- **Live `numba==0.60.0` CPU warm-cache crash fixed:** Initializing Numba's parallel runtime before loading cached 2-D CPU kernels eliminates the `SIGABRT (LLVM ERROR: Symbol not found: allocate_sched)` crash across consecutive Python processes (9/9 passing across default, OpenMP, and workqueue layers; warm reload 3.6–4.8 s).
- **Smoother 1-ULP out-of-sample novelty stability:** Smooth outer-shell tapering removes 1-ULP tie-shell jumps on continuous data (digits max diff 0.005981 → **0.0**) and reduces them on small tied grids (0.048445 → **0.000017**); large discrete lattices can still shift under 1-ULP rescaling.

![MERIDIAN 0.18.0 continuous-group preservation across gaps](docs/meridian-v018-the-cut.png)

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)

## Megascale Full-Row GPU Benchmark: 0.21.0 vs. 0.22.0

| Atlas / Workload | Wall Time (s) (0.21.0 → 0.22.0) | GPU Alloc GiB (0.21.0 → 0.22.0) | Host Peak GiB (0.21.0 → 0.22.0) | Recall@15 (0.21.0 → 0.22.0) | Trust@3k (0.21.0 → 0.22.0) | Global Sp (0.21.0 → 0.22.0) |
|---|---:|---:|---:|---:|---:|---:|
| **585k Human Lung (30-D, H100 warm, 2s)** | 3.84 → **2.84** (1.35×) | 1.26 → **1.09** | — | 0.2755 → 0.2756 | 0.9700 → 0.9695 | 0.6711 → 0.6706 |
| **1.26M Human Immune (50-D, H100 warm, 2s)** | 8.64 → **4.88** (1.77×) | 2.63 → **2.43** | — | 0.1269 → 0.1278 | 0.9539 → 0.9543 | 0.9074 → 0.9070 |
| **1.3M Mouse Brain (50-D, H100 warm, 5s)** | 8.78 → **5.05** (1.74×) | 2.28 → **2.06** | — | 0.2143 → 0.2138 | 0.9622 → 0.9620 | 0.9299 → 0.9301 |
| **14.27M 607-Species (307-D f16-exact, H100, 3s)** | 214.0 → **71.7** (**2.99×**) | 33.59 → **17.86** (**1.88×**) | 38.57 → 39.13 | 0.2647 → 0.2644 | 0.9075 → 0.9071 | 0.4800 → 0.4810 |
| **14.27M 607-Species (307-D float32, H100, 3s)** | 194.6 → **91.9** (**2.12×**) | 33.59 → **32.90** | 38.51 → 40.84 | — | — | — |
| **11M × 8, k = 50 (synthetic, 2.2B edges, H100, 1s)** | 197.8 → **55.3** (**3.58×**) | 35.22 → **27.16** | 6.08 → 12.27 | — | — | — |
| **10k × 36,601 Wide Synthetic (H100, 3s)** | 8.85 → **6.38** (1.39×) | 9.70 → **6.83** | 7.52 → 7.56 | — | — | — |
| **17.77M Census (50-D, 24 GB L4 streamed, 1s)** | 54.6 → 776.5 (all rows) | 2.05 → 11.73 | 8.62 → 37.09 | 0.0500 → **0.1582** (**3.16×**) | 0.9819 → **0.9942** | 0.7482 → 0.7453 |

*Warm lung, immune, and brain rows report Trust@15. In a separate fresh-process H100 series (seed 0 includes kernel compile), immune runs 10.08 → 6.27 s (1.61×), brain 9.69 → 5.93 s (1.63×), and lung 5.17 → 5.49 s (warm seeds 1–2: 4.04 → 3.58 s, 1.13×).*

*On 14.27M f16-exact, the 214.0 → 71.7 s speed and 33.59 → 17.86 GiB VRAM comparison ran paired on the same H100 (3 seeds); only the 3-seed 0.21.0 quality baseline ran on an H200 (0.22.0 on H100).*

*On 14.27M and 17.77M Census (1 run, float64 scorer), Recall@15 searches 3,000 sampled cells against every row; Trust@3k and Global Spearman use that 3,000-cell sample. On a 16 GiB container, 0.22.0 falls back to landmarks in 58.8 s.*

## Unified 8-Core CPU Atlases & Long-Group Integrity: 0.21.0 vs. 0.22.0

| Benchmark (Paired, 1 Seed for CPU Atlases) | Recall@15 (0.21.0 → 0.22.0) | Trust@3k (0.21.0 → 0.22.0) | Global Sp (0.21.0 → 0.22.0) | Integrity / NK | Wall (s) (0.21.0 → 0.22.0) |
|---|---:|---:|---:|---:|---:|
| **585k Human Lung (30-D, 8-vCPU, Euclidean)** | 0.2807 → 0.2804 | 0.9705 → 0.9704 | 0.6733 → 0.6726 | all-rows | 150.7 → 163.7 |
| **1.26M Human Immune (50-D, 8-vCPU, Euclidean)** | 0.1276 → 0.1262 | 0.9559 → 0.9556 | 0.9058 → 0.9056 | NK tear 0.51% → **0.34%** | 428.6 → **392.1** |
| **1.26M Human Immune (50-D, 8-vCPU, cosine)** | 0.1303 → 0.1299 | 0.9651 → 0.9652 | 0.9448 → 0.9448 | all-rows | 327.5 → **316.5** |
| **1.3M Mouse Brain (50-D, 8-vCPU, Euclidean)** | 0.2164 → 0.2155 | 0.9625 → 0.9632 | 0.9287 → 0.9283 | all-rows | 445.7 → **407.5** |
| **1.5M 607-Species (8-vCPU, Euclidean)** | 0.3654 → 0.3660 | 0.9354 → 0.9351 | 0.6651 → 0.6633 | all-rows | 371.1 → **368.2** |
| **10 Long Shapes × 3 Seeds (L4 / CPU)** | — | — | — | **0/30 cuts** (min 0.9905 GPU; 0.9906 CPU) | — |

## Direct-Path Benchmark: 0.21.0 vs. 0.22.0 (NVIDIA H100, 5 Interleaved Repeats)

| Dataset | Time 0.21.0 (s) | Time 0.22.0 (s) | VRAM 0.21.0 (MiB) | VRAM 0.22.0 (MiB) | Recall@15 0.21.0 | Recall@15 0.22.0 | Purity@15 0.21.0 | Purity@15 0.22.0 | Global Sp 0.21.0 | Global Sp 0.22.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fashion-MNIST 70K** | 1.147 | 1.298 ± 0.019 | 386.5 | 362.6 | 0.3888 | 0.3885 | 0.7806 | 0.7803 | 0.8826 | 0.8826 |
| **MNIST Digits 70K** | 1.308 | 1.415 ± 0.070 | 385.8 | 362.6 | 0.3833 | 0.3825 | 0.9452 | 0.9453 | 0.6539 | 0.6544 |
| **Heart 60K** | 1.107 | 1.415 ± 0.016 | 379.1 | 357.7 | 0.3521 | 0.3520 | 0.7258 | 0.7265 | 0.7921 | 0.7929 |
| **Immune 33K** | 1.085 | 1.485 ± 0.057 | 318.5 | 171.7 | 0.3001 | 0.2994 | 0.9365 | 0.9363 | 0.9506 | 0.9501 |
| **Hierarchical Tree 30K** | 0.868 | 1.271 ± 0.026 | 321.5 | 160.2 | 0.2088 | 0.2090 | 1.0000 | 1.0000 | 0.9093 | 0.9095 |
| **Hydra 22K** | 1.325 | 1.238 ± 0.018 | 243.6 | 151.8 | 0.4138 | 0.4134 | 0.8729 | 0.8737 | 0.9382 | 0.9382 |
| **Mammoth 10K** | 0.713 | 1.024 ± 0.019 | 99.7 | 138.3 | 0.8087 | 0.8082 | 0.9968 | 0.9968 | 0.9812 | 0.9811 |
| **Swiss Roll 15K** | 0.876 | 0.995 ± 0.025 | 194.7 | 128.7 | 0.8863 | 0.8856 | 0.9999 | 0.9999 | 0.3905 | 0.3905 |

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in 0.21.0 and 49/50 in 0.22.0 (0 false triggers on controls).

## Independent 21-Dataset Open Benchmark (0.21.0 vs. 0.22.0)

Five interleaved repeats on the frozen 21-dataset open harness (11 real + 10 curved, NVIDIA H100):

| Version (5 Repeats, H100) | Recall@15 | Trust@15 | Cont@15 | Global Sp | Unroll Sp (6) | Wall (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.21.0 | 0.6127 | 0.9813 | 0.9753 | 0.7943 | 0.9968 | 158.8 | 2335.8 |
| **MERIDIAN 0.22.0** | **0.6127** | **0.9814** | **0.9753** | **0.7943** | **0.9969** | **152.0** | **2115.5** |

All five null classes pass with **0 false unrolls**: depth nulls (0/4), row/column shuffle stability, 5-seed unroll flip share (0/20 datasets), bidirectional role-swap reference drift (0.0 across Jurkat and all five atlases), and structureless controls up to 2M rows (0 false unrolls).

![MERIDIAN 0.17.0 streaming and composition-shift benchmark plate](docs/meridian-v017-streaming.png)

### Independent Blind Held-Out Evaluation (0.21.0 Completed; 0.22.0 Pending)

An independent blind benchmark on 20 strictly unseen real cohorts (NVIDIA H100) evaluated **MERIDIAN 0.21.0** (not yet re-run on 0.22.0):

- **Blind `fit()` accuracy & speed (20 unseen cohorts):** MERIDIAN 0.21.0 ranked **#1 by mean on 6/9 metrics** (strict #1 on Recall@15 0.3579, Global Sp 0.8750, DEMaP 0.8240, Centroid Sp 0.8297; #1 mean Trust@15 0.9580, ARI 0.3241) and #2 on 3/9, at 1.58 s median wall, 583 MiB VRAM, 0/20 collapses.
- **Blind `transform()`:** Ran 2.31× faster than 0.19.0 (mean 36.1 ms) with 0.0000 reference drift and higher query-to-reference Recall@15 (0.3385), Global Sp (0.8615), and Centroid Sp (0.8105).
- **Blind caveats noted on 0.21.0:** The `numba==0.60.0` warm-cache CPU crash (0.22.0, plus defensive 3-D guard in 0.22.1) and CPU thread-count determinism (0.22.1) are **fixed**. Host RSS (~5.16 GiB median on GPU), frozen `partial_fit()` within-query recall (-1.08 pp), and 250k 50-D Gaussian `transform()` mode collisions remain open.

## 71-Dataset Benchmark — 0.21.0 vs. 0.22.0 (15 Methods, NVIDIA H100)

| Method (3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.22.0 (3-seed)** | **3.5536 ± 0.0222 (#1)** | 3.7594 | 3.2792 | 0.4883 | 0.4784 | 0.4828 | 0.9616 | 0.9612 | 0.7630 | 0.7349 | 0.8549 | 0.3505 | 0.1316 | 0.73 / 0.87 |
| MERIDIAN 0.21.0 (3-seed) | 3.5362 ± 0.0449 (#1) | 3.7395 | 3.2653 | 0.4883 | 0.4786 | 0.4829 | 0.9617 | 0.9613 | 0.7630 | 0.7350 | 0.8548 | 0.3494 | 0.1320 | 0.62 / 0.76 |
| AnchorMap 0.2.0 (pub., s0) | 4.3031 (#2) | 4.4225 | 4.1440 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3464 (#3) | 6.2236 | 4.1768 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8191 (#4) | 4.9613 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3809 (#5) | **3.5282 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4982 | 9.0047 | — | — | — | — | — | — | — | — | — | — | — |

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

## Honest Trade-Offs and Limitations

- **Host-backed streaming cost:** Keeping all 17.77M Census rows on one 24 GB L4 uses 37.1 GiB host RAM (vs. 8.6 GiB), 776.5 s (vs. 54.6 s), and 11.7 GiB VRAM (vs. 2.0 GiB), shifting Global Sp 0.7482 → 0.7453 for **3.16×** higher Recall@15 (0.0500 → 0.1582).
- **Small-dataset GPU latency & VRAM floor:** Across 71 small datasets (mostly N ≤ 70k), new CUDA operator setup raises H100 mean time 0.760 → 0.872 s (+15%, median 0.617 → 0.730 s, +18%) and mean VRAM 0.289 → 0.299 GiB. Small NVIDIA L4 fits can run up to 0.4–0.5 s slower (L4 digits VRAM 12.8 → 113.4 MiB), and the first fit in a fresh process compiles CUDA kernels once.
- **Extreme 1,500-outlier 1M input (`far1500_1m`):** The bounded-work mesh heuristic runs slower than 0.21.0 (7.39 → 17.81 s on H100) while keeping all 1M rows finite with no landmark fallback; a finer forced mesh runs faster on that input.
- **Host peak RAM on extreme edge counts & float32 atlases:** 64-bit edge packing raises host peak RAM on 11M × 8 (k = 50) from 6.08 → 12.27 GiB (cutting wall time 3.58× and GPU VRAM 23%), and on 14.27M float32 from 38.51 → 40.84 GiB (cutting wall time 2.12×).
- **Stacked `partial_fit()` & CPU Immune NK:** Uncapped stacked Global Sp shifts 0.7551 → 0.7542 (s10_BA), 0.6793 → 0.6715 (s50_AB), and 0.5485 → 0.5409 (s50_BA). On 8-core CPU 1.26M Immune, 4-seed mean crossing is flat (~4.43% vs. ~4.36%; seed-0 NK tear 0.51% → 0.34%).
- **Open non-derived constants (9):** MERIDIAN has zero dataset-specific tuning knobs and retains **9** open non-derived statistical constants (plus hardware/work-limit thresholds) audited in `docs/design-constants.md`. Full per-metric details are in `CHANGELOG.md`.

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)

## Quick Start

```bash
# CPU (installs the unified every-row CPU solver; GPU machines without cuda-bindings also use CPU)
pip install meridian-embed

# Recommended on NVIDIA GPUs (enables native CUDA kernels & full speed/VRAM scaling)
pip install "meridian-embed[cuda]"
```

```python
from meridian import MERIDIAN

# Dense array, sparse CSR matrix (including N > atlas_size), or cosine/correlation/precomputed
model = MERIDIAN().fit(X)
Y = model.embedding_

# Zero-drift inductive projection + calibrated OOD novelty diagnostics
res = model.transform_with_diagnostics(X_new)
Y_new, novelty = res["Y"], res["novelty"]
model.partial_fit(X_more)
Y_all = model.embedding_

# Drop-in AnnData helper (zero hard scanpy/anndata dependency)
# from meridian import embed_anndata
# embed_anndata(adata, use_rep="X_pca")
```

## License

MIT — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

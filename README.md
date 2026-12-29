# MERIDIAN (meridian-embed 0.29.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![CI](https://github.com/openevidence/meridian/actions/workflows/ci.yml/badge.svg)](https://github.com/openevidence/meridian/actions/workflows/ci.yml)

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**MERIDIAN** is a zero-tuning-knob manifold embedding library for tabular and single-cell data. It preserves local neighborhoods, unrolls curved manifolds without distorting flat clouds, and supports zero-drift out-of-sample `transform()` and streaming `partial_fit()` from small tables up to tens of millions of cells.

In **0.29.0**, MERIDIAN adds zero-dependency **PBX v1 (`.pbx`)** ingestion across `load_pbx()`, `fit()`, `transform()`, `partial_fit()`, `project_atlas()`, and `embed_anndata()` (local paths & HTTP(S)), fixes Euclidean zero-column invariance across all six scaling paths (`0.293 → 0.0`), adds shifted `float64` centering, and hardens `k = 0`, `partial_fit()`, and OOD pre-masking.

In **0.28.0**, stabilized CUDA meshes and single-batch OpenMP geodesic eigensolves speed H100 200k fits **1.39×** (**0.890 s**, -50.8 MiB RAM), C++20 `atlas_topk` and `place_landmarks` speed 220k 3-D CPU atlas projection **10.7×** (**7.27 s**), `GOMP_SPINCOUNT=0` fixes 3-D thread burn (9.19 → **3.18**), and `(1 + c d^2)^(-1/2)` fixes far-OOD folding (`#38`).

![MERIDIAN 0.28.0 matched H100 GPU speedups, 10.7× faster 8-core 3-D CPU atlas projection, far-OOD extrapolation, and transform parity](docs/meridian-v028-runtime-ood.png)

*Matched-hardware 0.27.1 vs. 0.28.0 wheels (zero PyTorch/NVRTC/cuBLAS): Panel A shows H100 50k–200k warm fits and geodesic cuts (-50.8 MiB RAM); Panel B shows 8-core 220k 3-D CPU atlas projection (10.7× faster, 344.2 → 228.5 s) and thread-burn fix (9.19 → 3.18); Panel C plots far-OOD rank order across all four backends (#38); Panel D shows 8-dataset transform parity and controls.*

In **0.27.1**, out-of-distribution novelty and `in_dist_support` (`ood.py`, `_incremental.py`) become scale-invariant across heteroscedastic references and rare clusters (fixing [#37](https://github.com/openevidence/meridian/issues/37), lifting diffuse-vs-OOD AUROC 0.000 → **1.000** and 15σ OOD support 0.995 → **0.000** with zero new constants).

In **0.27.0**, compiled C++20/OpenMP 3-D spatial kernels, worker-streamed host charts, and batched diagnostic reductions speed 8-core CPU 3-D fits **2.2×–3.1×** (60k 3-D in **36.7 s**, **1.78×** less RAM), accelerate 6-diagnostic queries **3.0×–4.2×**, cut 60k 2-D peak RAM **1.44×** (**229 MiB**), load **zero** Numba/LLVM/PyTorch on compiled CPU runs, and keep **bit-exact SHA-256 parity**.

![MERIDIAN 0.27.0 compiled 3-D CPU, streamed host chart, and GPU non-regression benchmarks](docs/meridian-v027-cpu-3d-streaming.png)

*Matched-hardware 0.26.0 vs. 0.27.0 wheels (zero PyTorch; zero Numba/LLVM on compiled CPU): Panel A shows 8-core EPYC AB/BA speedups (2.67× mean 60k 3-D, 3.01×–4.15× diagnostics, 1.12×–2.02× queries); Panel B shows 1.05×–1.78× lower peak CPU RAM with bit-exact SHA-256 parity; Panel C shows L4 GPU parity (within 17%) and null controls.*

In **0.26.0**, full-epoch CUDA Graph capture/replay, exact warp-tiled direct Cauchy repulsion (N ≤ 24,725), shared-memory warp Cholesky chart solves, and lossless deferred reference staging accelerated L4 fits **3.0×–5.5×** (10k in **0.38 s**, 4096-D in **0.30 s**) and cut total GPU + Host memory **2.1×–2.2×** (10k **522 MiB**, 14.3M Atlas **-8.0 GiB**).

![MERIDIAN 0.26.0 full-epoch CUDA graph speedups, total Host + VRAM memory cuts, and Open-20 quality parity](docs/meridian-v026-cuda-graphs.png)

*Strictly matched-hardware paired benchmarks (0.25.0 vs. 0.26.0 wheels, zero PyTorch/NVRTC/cuBLAS): Panel A shows L4 and H100 speedups (3.05×–5.46× warm L4, 2.03× Open-20 median, 1.13×–1.26× million-cell H100); Panel B shows Total (Host VmHWM + Peak Physical VRAM) cut 2.11×–2.19× on L4 and -8.0 GiB on 14.3M Atlas; Panel C confirms Open-20 quality within 0.00022 and L4 controls.*

In **0.25.0**, MERIDIAN removed PyTorch completely (`numpy`, `scipy`, and `numba` only), adding a C++20/OpenMP CPU accelerator (585k Lung 3.4× faster at 1,048 MiB on 8 CPU cores) and extending native CUDA Driver support to 3-D, `core`, compressed, precomputed, sparse, and `k>64` GPU routes.

![MERIDIAN 0.25.0 PyTorch-free matched 8-core CPU speed/RAM, matched GPU total memory and wide-D speedups, and quality parity](docs/meridian-v025-torchfree-cpu-gpu.png)

*Strictly matched-hardware benchmarks (0.24.0 vs. 0.25.0): Panel A compares 8-core AMD EPYC CPU runs (60k KMNIST time/RAM vs. PaCMAP/openTSNE/UMAP and 585k Lung, no PyTorch); Panel B compares NVIDIA L4/H100 GPU runs with Host + Peak VRAM totals (7.1× faster warm 4096-D `transform()` where cuBLAS is installed); Panel C shows Open-20 and 585k Lung quality parity and L4 controls.*

In **0.24.0**, eligible Linux `sm_80+` 2-D GPU runs moved to a native CUDA Driver + cuFFT runtime without importing PyTorch, Numba, or NVRTC, cutting GPU host RAM up to 10.4× (4,788 → 459 MiB; 424 MiB torch-free) and accelerating first L4 fits 4.3×–4.6×.

![MERIDIAN 0.24.0 PyTorch-free native GPU host memory reduction, cold-start and atlas speedups, and quality parity](docs/meridian-v024-native-memory.png)

*Paired L4 and H100 fresh-process runs (0.23.0 vs. 0.24.0 wheel): host `VmHWM` drops up to 10.4× in the same env (459 MiB; 424 MiB / 11.3× without PyTorch, 0 `libtorch`/`libnvrtc` mapped), first-call L4 `fit()`/`transform()` run 4.6×/34× faster, H100 atlases run 1.29×–1.35× faster, and Open-20 quality moves <0.001.*

In **0.23.0**, multi-scale local-rank ascent and rest-calibrated out-of-sample placement lifted Recall@1 by +15 to +29 pp across Open-20 (1.20× faster), Suite-71 (1.13× faster), and million-cell atlases, cut 250k Gaussian duplicate collisions 2,079/4,456 → 0, and lifted real single-cell frozen `partial_fit()` on 10/10 splits.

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

## What Changed in 0.29.0 (Zero-Dependency `.pbx` Ingestion, Euclidean Row-RMS Zero-Column Invariance & Hardening)

- **Zero-dependency `.pbx` ingestion (`_pbx.py`, `load_pbx`):** Local-path & HTTP(S) PBX v1 support across `fit()`, `transform()`, `partial_fit()`, `project_atlas()`, `fit_meridian_megascale()`, and `embed_anndata()`. Delegates to `panbiota_pbx`/`panbiota_atlas` when installed, else `numpy` + `zlib`, with CRC-32/bounds checks and `0.0` parity.
- **Euclidean row-RMS zero-column invariance & `X + 1e12` centering:** Replaces `sq_sum / (N * D)` with row-norm RMS `sq_sum / N` across all six scaling paths (`0.2929 → 0.0` scale error; `0.0` diff on aligned `D = 64 → 128` CPU) and shifts dense/backed `float64` centering by the first row (`3.4e-7` at `X + 1e12`).
- **Hardening (`_apart.py`, `_host/query.hpp`, `_kernels_cpu.py`, `_incremental.py`, `ood.py`):** Guards `k = 0` calls in `_apart.products` / `query.hpp` (eliminating a native crash), validates `atlas_size >= 4` in `partial_fit()`, and pre-masks invalid neighbor slots before indexing `d_ref` or multiplying distances in `ood.py` (`numpy 2.5.5` `-W error::FutureWarning` clean).

| Matched-Hardware Benchmark (0.28.0 → 0.29.0) | Hardware | Baseline | **New Value** | Gain / Notes |
|---|---|---|---|---|
| **Real PBMC +50 zero-col scale / norm diff** | L4 GPU | 0.2929 / 3.187 | **0.0000 / 0.0000** | Exact row-RMS invariance |
| **Real KMNIST +50 zero-col scale / norm diff** | L4 GPU | 0.2929 / 4.349 | **0.0000 / 0.0000** | Exact row-RMS invariance |
| **Aligned D=64→128 zero-col Y max diff** | 8-core CPU | 15.043 | **0.0000** | Bit-identical coordinates |
| **Shifted X + 1e12 scale rel error (ppm)** | 8-core CPU | 0.51 ppm | **0.34 ppm** | Shifted float64 centering |
| **L4 CUDA 5-class null suite wall / Host VmHWM** | L4 GPU | 8.317 s / 512.4 MiB | **7.538 s / 474.3 MiB** | **-38.1 MiB**, 5/5 nulls PASS |
| **CPU8 10k × 50 fit / transform median** | 8-core CPU | 1.234 s / 25.07 ms | **1.243 s / 24.44 ms** | Parity; 5/5 nulls PASS |
| **PBX SRR37077292 (48.8k × 5) L4 / CPU fit** | L4 / CPU | — | **1.524 s / 2.956 s** | 0.0 array & zstd/deflate diff |
| **PBX Xenium (36.6k × 248) L4 / CPU fit** | L4 / CPU | — | **1.626 s / 5.553 s** | 0.0 array & zstd/deflate diff |
| **PBX Proteomics PXD086832 L4 / CPU fit** | L4 / CPU | — | **0.222 s / 0.189 s** | Proteomics; 0.0 array & zstd/deflate diff |

*Note: All paired rows compare installed 0.28.0 vs. 0.29.0 wheels on identical hardware (zero PyTorch; zero NVRTC/cuBLAS on GPU; zero `zstandard` required for pure-stdlib `.pbx` counts). Five-class null controls pass with 0 false unrolls on CPU and L4 CUDA.*

## What Changed in 0.28.0 (Multi-Scale GPU Speedups, 10.7× 3-D CPU Atlas Projection & Order-Preserving OOD — Issue #38)

- **Faster multi-scale GPU fits (`_repulsion_cuda.py`, `_native/epochs.py`, `geodesic.py`):** Preserves the 14% two-grid box margin, moves `_Grid.refresh()` out of the CUDA-Graph key, isolates `combine()` coarse state, and uses single-batch OpenMP `det_eigvalsh_batch` in `geodesic.py` (H100 200k 1.232 → **0.890 s**, 100k **0.709 s**, 60k **0.593 s**, 50k **0.537 s**, -50.8 MiB RAM).
- **10.7× faster 3-D CPU atlas projection & thread-burn fix (`_host/query.hpp`, `_atlas.py`, `ood.py`, `_host/__init__.py`):** Compiles tiled OpenMP C++20 `atlas_topk` and `place_landmarks` kernels (220k 3-D `project_atlas` 77.63 → **7.27 s**, total wall 344.2 → **228.5 s**) and defaults `GOMP_SPINCOUNT=0` before loading `_accelerator` (4k 3-D effective threads 9.19 → **3.18**, bit-exact SHA-256).
- **Order-preserving far-OOD extrapolation (`#38`) & hardening (`_place.py`, `_apart.py`, `query.hpp`, `ood.py`, `anndata.py`):** Switches tangent scaling to `(1 + c d^2)^(-1/2)` with centered `scale_x / scale_q` Gram scaling on all four backends, adds non-tied MAD and `_safe_log_ratio` in OOD (null infs 30 → **0**), adds `query.hpp` bounds, and logs `adata.uns["meridian_provenance"]` (1.20 ms).

| Matched-Hardware Benchmark (0.27.1 → 0.28.0) | Hardware | Baseline | **New Value** | Gain / Notes |
|---|---|---|---|---|
| **H100 200k × 50 Brain warm fit (geodesic)** | H100 GPU | 1.232 s (144.3 ms) | **0.890 s (84.4 ms)** | **1.39×** (-343 ms) |
| **H100 100k × 50 Brain warm fit (geodesic)** | H100 GPU | 0.760 s (119.2 ms) | **0.709 s (76.8 ms)** | **1.07×** (-51 ms) |
| **H100 60k × 50 KMNIST warm fit (geodesic)** | H100 GPU | 0.625 s (89.9 ms) | **0.593 s (53.1 ms)** | **1.05×** (-32 ms) |
| **H100 50k × 50 Brain warm fit (geodesic)** | H100 GPU | 0.592 s (84.6 ms) | **0.537 s (45.9 ms)** | **1.10×** (-55 ms) |
| **H100 suite Total memory (Host + VRAM)** | H100 GPU | 2390.4 MiB | **2339.6 MiB** | **-50.8 MiB** (1391 VRAM) |
| **H100 250k × 50 Gaussian fit / transform** | H100 GPU | 1.140 s / 98.3 ms | **1.092 s / 112.0 ms** | **1.04×** fit, 0 dups |
| **CPU8 220k × 50 Brain 3-D atlas / total** | 8-core CPU | 77.63 s / 344.2 s | **7.27 s / 228.5 s** | **10.7× / 1.51×** |
| **CPU8 4k × 30 3-D eff threads / wall** | 8-core CPU | 9.19 / 10.63 s | **3.18 / 10.19 s** | **2.89×** fewer threads |
| **CPU8 60k KMNIST 2-D / 3-D AB/BA wall** | 8-core CPU | 5.45 s / 33.46 s | **5.72 s / 34.43 s** | Bit-exact SHA-256 |
| **Issue #38 Sp[10,80]: CUDA / Atlas CPU** | H100 / CPU | 0.245 / 0.589 | **0.987 / 0.996** | **+0.74 / +0.41** (5-seed) |
| **Issue #38 Sp[10,80]: Compiled / Portable** | 8-core CPU | -0.112 / -0.130 | **0.882 / 0.902** | **+0.99 / +1.03** (5-seed) |
| **Held-out 8-dataset transform R@15 / R@1** | 8-core CPU | 0.6104 / 0.3090 | **0.6105 / 0.3201** | **+0.0001 / +0.0111** |
| **Extreme 1e35/1e-5 null infinities** | 8-core CPU | 30 | **0** | 0 non-finite; 10k SHA-256 1.20 ms |

*Note: All rows compare installed 0.27.1 vs. 0.28.0 wheels on identical hardware (zero PyTorch; zero NVRTC/cuBLAS on GPU). Defaulting `GOMP_SPINCOUNT=0` trades +0.27 s (+4.9%) on 60k 2-D and +0.97 s (+2.9%) on 60k 3-D CPU (bit-exact SHA-256) to eliminate >8 thread oversubscription; five-class null controls pass with 0 false unrolls on CPU, L4, and H100.*

## What Changed in 0.27.1 (Scale-Invariant OOD Calibration — Issue #37)

- **Pure dimensionless local-isolation novelty (`ood.py`, `_incremental.py`):** Removes the global `log_scale` term from `fit_ood_state()`, `score_ood()`, and `_merge_ood_state_append()`, scoring novelty strictly from shell-weighted `log(d_q / scale_q)` so diffuse or rare reference clusters are not penalized ([#37](https://github.com/openevidence/meridian/issues/37)); adds zero constants (9 open).
- **Backward checkpoint compatibility:** Pre-0.27.1 saved checkpoints whose `_ood_state` carries legacy `st_s` still load, score bit-identically against their stored reference null, and support `partial_fit()` appends without error.

| Matched-Hardware OOD & Runtime Check (0.27.0 → 0.27.1) | Hardware | Novelty AUROC | In-Dist Support | OOD Support | Runtime / Peak Mem |
|---|---|---:|---:|---:|---|
| **Issue #37 5-seed Diffuse vs. 15σ OOD** | 8-core CPU | 0.0000 → **1.0000** | 0.7873 → **0.9438** | 0.9953 → **0.0000** | 100% OOD < 0.90 |
| **Swept Heteroscedastic (7 configs, Euc+Cos)** | 8-core CPU | 0.5000 → **1.0000** | 0.8924 → **0.9434** | 0.9679 → **0.0000** | r = 2–10×, 30/70–90/10 |
| **Rare 5% Reference Subpop (n=50) vs. OOD** | 8-core CPU | 0.0000 → **1.0000** | 0.3219 → **0.9866** | 0.5367 → **0.0000** | 3% rare < 0.90 |
| **Heteroscedastic Incremental Append** | 8-core CPU | 0.0000 → **1.0000** | 0.8251 → **0.9484** | 0.9986 → **0.0000** | Frozen ref append |
| **Real PBMC Cosine Holdout (B cells / Mono)** | 8-core CPU | 0.9999 → 0.9944 | 0.9359 → **0.9367** | 0.0065 → 0.0768 | Mono 0.9935 AUROC |
| **Real Digits 10-Class Holdout Mean** | 8-core CPU | 0.9835 → 0.9777 | — | — | Uniform 30-D 5σ 0.9436 |
| **CPU8 10k × 50 Fit / Diag / VmHWM Parity** | 8-core CPU | — | — | — | 1.019 → **1.011 s** / 292.8 MiB |
| **L4 GPU Issue #37 & 10k × 50 Parity** | NVIDIA L4 | 0.0000 → **1.0000** | 0.7647 → **0.9234** | 0.9953 → **0.0000** | 0.376 s / 635.8 MiB (231 VRAM) |

*Note: All OOD and runtime rows compare installed 0.27.0 vs. 0.27.1 wheels on the same hardware (zero PyTorch; zero NVRTC/cuBLAS on L4). Minor 0.0007–0.0058 real-class AUROC differences on PBMC/digits reflect removing global density weighting so diffuse real subpopulations stay calibrated; five-class null controls pass with 0 false unrolls on CPU and CUDA.*

## What Changed in 0.27.0 (Zero-JIT Compiled 3-D CPU, 3–4× Faster Diagnostics & Streamed Host Charts)

- **Compiled C++20/OpenMP 3-D runtime (`_host/spatial.hpp`, `volume.hpp`, `charts.hpp`, `contrast.hpp`, `local.hpp`, `paths.hpp`):** Compiles every remaining 3-D CPU kernel with zero Numba/LLVM imports. On 8 AMD EPYC cores, 60k 3-D fit drops 98.18 → **36.71 s** (**2.67×** mean; **3.13×** cold), warm fit drops **2.20×** (**36.59 s**), and peak RAM drops **1.78×** (**656 MiB**).
- **Worker-streamed host charts & diagnostics (`_host/query.hpp`, `locate.hpp`, `_calibrate_cpu.py`):** Streams lower-triangular chart features per OpenMP worker (removing `M × k × (k + 1)` cubes) and fuses diagnostic reductions. 10k queries run **1.12×–2.02× faster**, 6-diagnostic queries run **3.01×–4.15× faster** (**0.161–0.181 s**), and 60k 2-D peak RAM drops **1.44×** (**229 MiB**).
- **Early CPU graph finalization & hardening (`meridian.py`, `spatial.hpp`, `query.hpp`, `ranks.hpp`):** Finalizes CPU `all_rows` adjacency before target allocation (585k Lung 47.15 → **44.41 s**, **1,007 MiB**), adds index-bounds `require()` checks, enforces 8-byte alignment in `_calibrate_cpu.py`, and keeps bit-exact SHA-256 parity vs. 0.26.0.
- **Unregressed GPU CUDA Graphs:** Verified on NVIDIA L4 (10k warm 0.401 → **0.370 s**, 524 MiB Total; 2k × 4,096 warm 0.307 → 0.312 s, 633 MiB Total; 250k Gaussian Total 2,239 → **2,190 MiB**, 0/0 dups, 0.0 drift; 0 `libtorch`/`libnvrtc`/`libcublas`).

| Matched-Hardware Benchmark (0.26.0 → 0.27.0) | Hardware | Peak Mem (MiB) | CPU/GPU Fit Wall (s) | Query / Diag Wall (s) | Parity / Controls |
|---|---|---:|---:|---:|---|
| **CPU8 60k × 50 KMNIST 3-D (AB/BA)** | 8-core CPU | 1166.6 → **655.6** (1.78×) | 98.18 → **36.71** (2.67×) | diag 0.561 → **0.161** (3.48×) | Bit-exact SHA-256, 0 Numba/LLVM/torch |
| **CPU8 60k × 50 KMNIST 2-D (AB/BA)** | 8-core CPU | 329.7 → **228.8** (1.44×) | 5.48 → **5.00** (1.10×) | diag 0.690 → **0.166** (4.15×) | tr 0.310→**0.154 s**, exact T=1/4/8 |
| **CPU8 220k × 50 Clustered 2-D** | 8-core CPU | 532.5 → **494.6** (1.08×) | 20.89 → **18.30** (1.14×) | diag 0.706 → **0.177** (3.98×) | tr 0.329→**0.191 s**, bit-exact SHA-256 |
| **CPU8 585k × 30 Human Lung 2-D** | 8-core CPU | 1060.0 → **1006.8** (1.05×) | 47.15 → **44.41** (1.06×) | diag 0.545 → **0.181** (3.01×) | tr 0.369→**0.267 s**, exact all 585k rows |
| **L4 10k × 50 GPU (regression gate)** | NVIDIA L4 | 523.7 → 524.2 (Host+VRAM) | 0.401 → **0.370** (warm) | tr 0.008 → **0.008** (7.5 ms) | cold 0.771→**0.694 s**, 0 torch/nvrtc |
| **L4 2k × 4096 Wide-D (regression gate)** | NVIDIA L4 | 632.1 → 632.5 (Host+VRAM) | 0.307 → 0.312 (warm) | tr 0.019 → 0.021 (20.5 ms) | Same 304 MiB VRAM, 0 cublas |
| **L4 250k / 250k 50-D Gaussian** | NVIDIA L4 | 2239.2 → **2190.4** (Total) | 4.206 → 4.275 (fit) | pf 4.749 → **4.505** (1.05×) | 0/0 dups, 0.0 drift, 0 false unrolls |

*Note: All four 8-core CPU workloads produce bit-identical SHA-256 embeddings, queries, and diagnostics vs. 0.26.0 (0 Numba, 0 LLVM, 0 PyTorch loaded); L4 GPU differences stay within 17% single-run noise (10k 1st transform 16.5 → 19.2 ms, 2nd 7.65 → 7.54 ms; warm fit 0.401 → 0.370 s) with identical physical VRAM (232 / 304 / 1,286 MiB).*

## What Changed in 0.26.0 (Full-Epoch CUDA Graphs, Shared-Warp Chart Solve & 2.2× Lower Total GPU Memory)

- **Full-epoch CUDA Graph replay & device clock (`_native/epochs.py`, `motion.py`, `direct.py`):** Captures planar GPU epochs into CUDA graphs driven by a device-resident clock with exact warp-tiled `Direct` repulsion (N ≤ 24,725). L4 warm 10k drops 1.154 → **0.378 s** (**3.05×**), Open-20 median drops **2.03×** (0.529 s), and H100 ≤10k cohorts run **2.0×–2.4× faster**.
- **Shared-warp Cholesky chart & deferred reference staging (`_place.py`, `_native/reference.py`):** Warp shared-memory Cholesky cuts L4 VRAM **3.0×** (676 → **230 MiB** on 10k; 918 → **302 MiB** on 4096-D), and lossless GPU/float16 reference staging cuts L4 total memory **2.11×–2.19×** (522 / 630 MiB) and saves **8.0 GiB** on 14.27M Atlas (47.1 → **39.1 GiB**).
- **Zero-cuBLAS wide-D speed & exact quality/CPU parity (`_native/products.py`, `_screen.py`, `_ranks.py`):** Thin float64 tiles and Morton spatial ranks speed L4 2k × 4,096 warm fit **5.46×** (0.300 s) and `transform(500)` **7.77×** (22.9 ms) with 0 `libcublas`. Open-20 quality stays within 0.00022 (6/9 rise, 0 dups), and 8-core CPU outputs stay bit-exact.
- **Lifecycle & memory hardening:** Fixed `Direct` `renew=False` first-call normalization, added stream-event synchronization on deferred `Reference.buffer`, immediate VMM trim when the last device tensor dies, fine-mesh + cell-table VRAM shrink-back when outlier spans contract, exception-safe graph capture teardown, and 0 unguarded `torch` imports across `tests/`.

| Matched-Hardware Benchmark (0.25.0 → 0.26.0) | Hardware | Total Mem (MiB, Host+VRAM) | Graph Fit Wall (s) | Repeat / Query Wall | Quality / Parity |
|---|---|---:|---:|---:|---|
| **L4 10k × 50 (cold / warm / tr)** | NVIDIA L4 | 1101.0 → **521.9** (292+230) | 2.283 → **0.762** (cold) | 1.154 → **0.378 s** (warm) | tr 19.7→**8.5 ms**, 0 torch/nvrtc/cublas |
| **L4 2k × 4096 Wide-D (no cuBLAS)** | NVIDIA L4 | 1381.3 → **630.4** (328+302) | 2.283 → **0.646** (cold) | 1.636 → **0.300 s** (warm) | tr 178.1→**22.9 ms** (7.8×), 0 cublas |
| **L4 250k / 250k 50-D Gaussian** | NVIDIA L4 | 1544.7 → **1474.1** (438+1036) | 4.929 → **4.199** (fit) | 4.766 → **4.387 s** (pf) | tr 0.404→**0.371 s**, 0/0 dups, 0.0 drift |
| **L4 Open-20 (20 sets, 3 seeds)** | NVIDIA L4 | 1616.4 → **1615.1** (Host) | 1.277 → **0.786** (mean) | 1.073 → **0.529 s** (med) | R1 0.7909, R15 0.6544, T15 **0.9823**, ARI **0.4162** |
| **H100 1.3M Mouse Brain (50-D)** | NVIDIA H100 | 4626.3 → **4478.8** (1258+3221) | 5.941 → **4.721** (cold) | 4.964 → **4.367 s** (warm) | Host RAM 1783→**1258 MiB** (-526 MiB) |
| **H100 14.27M Atlas607 (307-D f16)** | NVIDIA H100 | 48185.5 → **40003.0** (17844+22159) | 73.632 → **64.938** (fit) | — | **-8.0 GiB** total (-9.78 GiB Host RAM) |
| **H100 Real Open-10 (3 warm reps)** | NVIDIA H100 | 1526.0 → 1539.2 (668+871) | 0.717 → **0.561** (mean) | 0.688 → **0.499 s** (med) | N≤10k 2.0×–2.4× faster (zeisel 0.396→**0.165 s**) |
| **8-Core CPU 10k × 50 (bit-exact)** | 8-core CPU | 157.0 → **156.3** (Host) | 1.345 → **1.302** (fit) | 0.052 → 0.052 s (tr) | Bit-exact SHA-256 vs. 0.25.0, 0.0 T=1/4/8 |

*Honest trade-offs: L4 10k frozen `partial_fit(1k)` runs slower (0.187 → 0.467 s) due to single-batch chart setup, H100 `davie2018_drosophila_brain57k` is flat (+6 ms, 1.013 → 1.019 s), H100 Brain/Atlas resident reference staging trades +0.37/+1.79 GiB VRAM for -0.51/-9.78 GiB Host RAM (net -0.14/-7.99 GiB Total saved!), and Open-20 quality moves ≤0.00022.*

## What Changed in 0.25.0 (100% PyTorch-Free CPU + 3-D + GPU, 3.4× Faster 8-Core CPU & Faster Wide-D GPU)

- **PyTorch removed completely (`pyproject.toml`, `src/meridian/_host/`, `_arrays.py`):** Dependencies drop to `numpy>=1.24`, `scipy>=1.10`, and `numba>=0.59`. A `cp311-abi3` C++20/OpenMP CPU accelerator (runtime AVX-512/AVX2/scalar + portable fallback) replaces PyTorch on CPU; 8-arch cubins cover 3-D, 4-D, `core`, compressed, precomputed, sparse, and `k>64` on GPU without NVRTC.
- **Matched 8-core CPU breakthroughs (AMD EPYC):** 585k Human Lung runs **3.4× faster** (159.5 → **47.0 s**) with **2.1× less RAM** (2,161 → **1,048 MiB**, 0 PyTorch/Numba), cold start drops 109× (0.27 s), and Purity@15 holds (0.9636). On 60k KMNIST 2-D (one cold run each), 0.25.0 takes **22.0 s** / **260 MiB**, ahead of PaCMAP (34.3 s / 464 MiB), openTSNE, and UMAP.
- **Matched GPU speedups & Total (`Host + Peak VRAM`) memory:** Lazy `ctypes` `libcublas` (where installed, for inner k > 1,024, with fp64 wide-D ranking and native fallback) speeds warm 2k × 4,096 `transform()` **7.1×** (0.356 → **0.0505 s**) and `fit()` **1.47×** (1.704 → **1.163 s**). Faster dispatch also trims warm L4 10k/15.5k/Open-20 and H100 1.3M/14.3M fits.
- **Seamless migration, `fit_backend_`, & hardening:** `MERIDIAN.load()` decodes pre-0.25.0 PyTorch CPU checkpoints directly without PyTorch installed, `model.fit_backend_` reports `"native"` or `"cpu"` without altering `fit_route_`, streamed GPU `Table`/`Rows` `.is_cuda` and unfitted `partial_fit()` guards are fixed, and Open-20 3-seed quality matches 0.24.0 within <0.001 (0 duplicates).

| Matched-Hardware Benchmark (0.24.0 → 0.25.0) | Hardware | Peak Memory (MiB) | Primary Wall (s) | Repeat / OOS Wall (s) | Quality / Parity |
|---|---|---:|---:|---:|---|
| **585k Human Lung (30-D, AB/BA)** | 8-core CPU | 2160.9 → **1048.0** (Host) | 159.53 → **47.00** | 0.309 → **0.188** (tr2k) | Pur 0.9633→**0.9636**, R15 0.2837→0.2830 |
| **60k KMNIST 2-D (cold, 8-core)** | 8-core CPU | 856.2 → **260.0** (Host) | 37.22 → **21.96** | PaCMAP 34.32s / 464 MiB | Faster & lower RAM than UMAP/openTSNE/PaCMAP |
| **60k KMNIST 3-D (cold / warm)** | 8-core CPU | 1346.3 → **1046.0** (Host) | 116.41 → 126.26 (cold) | 43.78 → **0.164** (tr10k) | Warm fit 81.94→87.65s, -22% RAM |
| **L4 10k × 50 (std / wheel-only)** | NVIDIA L4 | 802.7 → **749.7** (405+345) | 2.235 → **1.659** | 1.263 → **1.187** (warm) | Wheel-only 770.2 MiB (425+345), 0 libtorch/nvrtc |
| **L4 15.5k × 307 (warm 5-rep)** | NVIDIA L4 | 555.8 → **510.9** (Host) | — | 1.441 → **1.346** (warm) | 0 PyTorch imported |
| **L4 2k × 4096 Wide-D (cuBLAS)** | NVIDIA L4 | 1053.5 → 1836.1 (1229+607) | 2.156 → **2.021** | 0.356 → **0.0505** (tr) | Warm fit 1.704→**1.163 s** (1.47×) |
| **L4 250k / 250k 50-D Gaussian** | NVIDIA L4 | 1775.7 → 1776.4 (665+1111) | 5.007 → **4.848** | 5.164 → **4.889** (pf) | 0/0 dups, 0.0 drift, alpha_geo 0.0 |
| **L4 Open-20 (20 sets, 3 seeds)** | NVIDIA L4 | 1649.3 → 1650.9 (Host) | 1.418 → **1.315** (mean) | — | R1 0.7909, R15 **0.6545**, T15 **0.9824**, ARI **0.4164** |
| **H100 1.3M Mouse Brain (50-D)** | NVIDIA H100 | 4153.4 → 4154.5 (1384+2771) | 6.441 → **5.572** | 5.187 → **5.072** (warm) | 0 PyTorch imported |
| **H100 14.27M Atlas607 (307-D)** | NVIDIA H100 | 48221.4 → 48895.2 (28498+20397) | 74.579 → **69.890** | — | 1.07× faster (-4.69 s), 0 PyTorch |

*Honest trade-offs: 60k 3-D CPU `fit()` adds +8.5% cold / +7.0% warm (warm 10k `transform()` 0.23 → 0.35 s) while cutting RAM 22% and speeding cold `transform()` 267×. Loading optional `libcublas` for inner dimension k > 1,024 raises total memory on 2k × 4,096 (1,053 → 1,836 MiB) and 14.3M × 307 (47.1 → 47.7 GiB); L4 10k `transform(1k)` shifts 0.030 → 0.035 s.*

## What Changed in 0.24.0 (PyTorch-Free Native 2-D GPU Runtime & 11× Lower Host RAM)

- **Native CUDA Driver + cuFFT runtime (`src/meridian/_native/`, `_arrays.py`):** Eligible Linux `sm_80+` 2-D GPU calls run on stream-ordered CUDA Driver arrays with precompiled 8-arch cubins (`sm_80..sm_120`) and **zero `torch`/`numba`/`nvrtc` imports**. Version 0.24.0 still required PyTorch and Numba for CPU, 3-D, `core`, compressed, precomputed, and `k>64` paths.
- **Up to 10.4× lower host RAM (`VmHWM`) & 4.6× faster first calls:** Fresh L4 10k × 50 RAM drops 4,788 → **459 MiB** (10.4×; **424 MiB** without PyTorch, 0 `libtorch`/`libnvrtc` mapped). `import` drops 2.60 → **0.018 s** (147×), first `fit()` 10.49 → **2.29 s** (4.6×), first `transform()` 0.981 → **0.029 s** (34×), and first frozen `partial_fit()` 0.821 → **0.213 s** (3.9×).
- **Faster million-cell H100 atlases & 250k Gaussian stress:** H100 1.3M Brain cold fits drop 13.69 → **5.78 s** (2.37×), warm fits 6.46 → **4.80 s** (1.35×), and RAM 6,641 → **2,159 MiB** (-4.38 GiB). 14.27M Atlas drops 86.71 → **67.16 s** (1.29×) saving 4.81 GiB (32.07 → 27.26 GiB). L4 250k Gaussian `fit()`/`transform()` run 2.43×/3.87× faster with 5.3× less RAM and 0 dups.
- **Hardening, packaging & 0.0 CPU determinism:** Decoupled `libcufft` from `nvidia-cuda-nvrtc`, deferred sticky GPU index checks, `O(prefix)` large-N permutations (N ≥ 215M), `mmap` pin cleanup, `data_ptr()` graph keys, 0.54 MiB pure source sdist + 8.53 MiB 8-arch CUDA wheel (35.4 s build), single-column `mean_around()` guard, and exact 0.0 CPU T=1/4/8 determinism.

| Paired GPU & CPU Benchmark (0.23.0 → 0.24.0) | Host VmHWM (MiB) | Cold / Fit Wall (s) | Warm / OOS Wall (s) | Quality / Parity |
|---|---:|---:|---:|---|
| **L4 10k × 50 (fresh process, std env)** | 4788.1 → **458.5** | 10.490 → **2.288** | 1.024 → 1.236 (warm) | tr 0.981→**0.029s**, pf 0.821→**0.213s** |
| **L4 10k × 50 (isolated, no torch/nvrtc)** | 4788.1 → **423.9** | 10.490 → **2.358** | 0.981 → **0.049** (tr) | 0 `libtorch`, 0 `libnvrtc` mapped |
| **L4 15.5k × 307 (fresh process)** | 4833.2 → **542.1** | 10.180 → **2.345** | 1.183 → 1.388 (warm) | tr 0.931→**0.034s**, pf 0.774→**0.242s** |
| **L4 250k / 250k 50-D Gaussian** | 5276.8 → **1004.7** | 13.132 → **5.409** | 1.549 → **0.400** (tr) | 0 dups, 0.0 drift, std 0.9056→**0.9065** |
| **L4 2k × 4096 Wide-D** | 4841.4 → **525.4** | 2.165 → **1.690** | 1.003 → **0.359** (tr) | `torch_loaded = False` |
| **L4 Open-20 Suite (20 sets, 3 seeds)** | 6100.0 → **1692.7** | 1.321 → 1.378 (mean) | — | R1 0.7912→0.7911, R15 0.6550→0.6544, GSp 0.7854→**0.7857** |
| **H100 1.3M Mouse Brain (50-D)** | 6641.3 → **2158.7** | 13.689 → **5.780** | 6.461 → **4.802** (warm) | `torch_loaded = False`, finite |
| **H100 14.27M Atlas607 (307-D f16)** | 32835.6 → **27913.3** | 86.708 → **67.158** | — | -4.81 GiB RAM, `torch_loaded = False` |
| **CPU 2-D & 3-D (Spot T=4, v0.23.0 parity)** | 1833.0 (unchanged) | 0.432 / 12.071 (dig 2D/3D) | 0.0 max diff (T=1/4/8) | Bit-exact CPU parity vs. 0.23.0 |

*Honest trade-offs: repeat small-N L4 fits are slower (10k: 1.024 → 1.236 s; 15.5k: 1.183 → 1.388 s; Open-20 slower on 19/20 sets, median +0.30 s / 1.35×), and repeat wide-D 2k × 4,096 calls without cuBLAS run ~2.1× (`fit`) / ~10.7× (`transform`) slower (0.805 → 1.696 s / 0.044 → 0.474 s) while cutting RAM 8.4×–9.2× and accelerating first calls. Open-20 quality moves <0.001.*

## What Changed in 0.23.0 (Multi-Scale Local Order, Collision-Free Out-of-Sample & Faster Frozen `partial_fit()`)

- **Multi-scale local-rank ascent (`_ranks.py`, `_map_tree.py`):** Raises neighbor recall across scales 1 to 4k with a 0.001 entropy push and one-sided room hold. Open-20 (3 seeds) Recall@1 jumps 0.4962 → **0.7909** (+29.5 pp, 20/20 up), Recall@15 rises 0.6320 → **0.6550** (20/20 up), wall drops 1.20×; Suite-71 improves all 6 metrics.
- **Collision-free `transform()` & frozen `partial_fit()` (`_place.py`, `_relax.py`):** Hub-weighted beta-recall placement and James-Stein rest calibration eliminate 250k Gaussian duplicates (**2,079 → 0** in `transform()`, **4,456 → 0** in frozen `partial_fit()`), restore spread (0.6978 → **0.9029**), cut radial KS 3.76× (0.3241 → **0.0862**), and run 2.40× faster.
- **Real single-cell splits & wide-D VRAM (`_apart.py`):** Across 10 random and unseen-class biological splits, frozen `partial_fit()` wins 10/10 splits (+3.6 pp within-batch R@15, +29.7 pp union R@1, 0.0 reference drift, 0 duplicates). In-place wide-feature scanning cuts `transform()` VRAM 3.65× at D = 1024 and 2.21× at D = 4096.
- **Precision hardening & preserved 0.0 CPU determinism:** Fixes extreme 1e20 batch-outlier NaNs in `_place.py` (0/150 NaNs on CPU and CUDA), 1-ULP within-batch search losses, float64 OOD diagnostic rounding (`ood.py`), and disconnected `metric="precomputed"` CPU reductions (0.0 across T = 1, 4, and 8).

| Paired L4 Benchmark (0.22.1 → 0.23.0) | Top-1 Recall | Recall@15 | Trust@15 / Spread | Global Sp / KS | Wall (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **Open-20 (20 sets, 3 seeds)** | 0.4962 → **0.7909** | 0.6320 → **0.6550** | 0.9824 → **0.9825** | 0.7881 → 0.7854 | 1.532 → **1.275** | 198.5 → **194.0** |
| **Suite-71 (71 sets, 3 seeds)** | 0.4152 → **0.6927** | 0.4834 → **0.4945** | 0.9223 → **0.9236** | 0.7631 → **0.7637** | 1.609 → **1.429** | 379.7 → **378.8** |
| **Real Single-Cell Frozen Updates (10 splits)** | 0.2482 → **0.5452** | 0.3834 → **0.4189** | 0.8435 → **0.8450** (Pur, 9 labeled) | 0.3874 → **0.4212** (Uni) | 1.010 → **0.769** | 280.7 → **256.4** |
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

### Independent Blind Held-Out Evaluation (0.27.0 Strictly Matched Hardware)

An independent blind benchmark on 20 unseen real cohorts evaluated **MERIDIAN 0.27.0** under strictly matched hardware (8-core AMD EPYC CPU vs. CPU; NVIDIA H100 GPU vs. GPU counting Total = Host `VmHWM` + Peak NVML VRAM, zero PyTorch and zero Numba loaded):

- **Blind accuracy & controls (20 unseen cohorts):** Holds **5/9 strict 95% #1 of 8** (6/9 by mean, none below #2): Trust@15 (0.9609 CPU / 0.9598 GPU), Recall@15 (0.3646), Global Sp (0.8743), DEMaP (0.8243); 0.0 OOS drift, 12/12 exact 0.0 T = 1/4/8 CPU determinism, 0/0 250k Gaussian duplicates, and 0 false unrolls across all 5 null classes.
- **Matched 8-core CPU vs. CPU:** Strict **#1 of 8 non-PCA methods on Host RAM** (**420.3 MiB** mean; 1.72× below PaCMAP 721.5 MiB, 2.31× below AnchorMap CPU 970.3 MiB) and **3.15× faster** same-VM (59.35 → **18.85 s**; beats 6/7 CPU incumbents 3.62×–7.72×, 1.31× behind AnchorMap 14.35 s); 3-D CPU cuts median RAM 46.8% and runs 2.32× faster by median.
- **Matched H100 GPU vs. GPU (Total = Host + Peak VRAM):** Strict **#1 on Total Memory** (**1,499.6 MiB** = 449.3 + 1,050.3; 4.78× below cuML UMAP, 5.55× below AnchorMap GPU), **#1 cold** (**1.914 s**), and **#1 megascale** (1.3M Brain **4.46 s** / 4,019 MiB; 1M Synth **3.46 s**); warm mean (**1.556 s**) beats AnchorMap GPU (1.644 s) and trails cuML UMAP (1.181 s).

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
# CPU
pip install meridian-embed

# NVIDIA Ampere or newer on Linux, with a compatible driver
pip install "meridian-embed[cuda]"
```

New fits, projections and updates use NumPy, SciPy and Numba, not PyTorch. Linux x86-64 wheels include compiled CPU kernels that detect the processor at run time. Other installations use the portable implementation, which compiles its kernels on first use. Both use the same estimator options. Use `device="cpu"` to keep an operation on the host.

The CUDA extra installs cuFFT (`nvidia-cufft-cu12`); precompiled Linux wheels already bundle 8-arch cubins (`sm_80..sm_120`) covering 2-D, 3-D, 4-D, `core`, compressed, precomputed, sparse, and `k>64` routes without NVRTC at runtime (if `libcublas` is also installed, inner products with `k > 1,024` use it automatically). Automatic device selection falls back to CPU if no supported GPU is present.

Legacy pre-0.25.0 PyTorch CPU checkpoints load directly in `MERIDIAN.load()` without PyTorch installed; calling `model.save(...)` rewrites them in the native format.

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

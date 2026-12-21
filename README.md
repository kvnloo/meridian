# MERIDIAN (meridian-embed 0.12.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`). It supports streaming dense and sparse CSR datasets, compiled multi-core CPU kernels, and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants. Fixed dimensionless constants are listed in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default 200,000), it switches from all-row optimization to streaming landmark-atlas projection and all-row 512-point local chart refinement.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (not yet re-rendered for 0.12.0; see the 0.12.0 tables below for current timings, VRAM, and accuracy). In panel D, the grey line is a pre-release build before anchoring the CUDA-graph memory pool, not 0.8.0 (whose reserved memory stays flat).*

---

## Highlights in 0.12.0

MERIDIAN 0.12.0 cuts GPU wall time by up to 37%, cuts peak GPU VRAM by 2–3× (1.3M cells in 2.2 GB; 13.9M cells in 2.5 GB), raises default 2D resolution to 1024×1024 with exact repulsion up to 16,384 points, and sweeps all **7 of 7** ranking metrics against AnchorMap 0.2.0 on the 71-dataset suite.

- **2–3× lower peak GPU VRAM (`primitives.py`, `geodesic.py`):** Exact CUDA k-NN bounds its query chunk to a 256 MiB buffer and frees `d2` between blocks; affinity symmetrization frees dead intermediates promptly; geodesic thickness caps its CUDA batch budget at `min(free_vram // 8, 64 MiB)`. Peak VRAM drops 6,555 to 2,229 MiB on 1.3M mouse brain cells, 6,766 to 2,459 MiB on the 13.9M-cell atlas, and 0.694 to 0.391 GB mean (mean-of-max 3.936 to 2.325 GB; worst seed 4.849 to 2.325 GB) on the 71-dataset suite.
- **Fused CUDA kernels and graphed box refresh (`_opt_cuda.py`, `primitives.py`, `meridian.py`):** Added 2D-tiled shared-memory `exact_cauchy_repulsion_2d_cuda` (zero N×N matrix, 17.9× faster than PyTorch GEMM at 3,072), column-major coalesced `lmc_grad_bal_cuda` with tiled landmarks and 64-bit offsets, fused 2-pass `patch_grad_2d_cuda`, contiguous `torch.topk` robust quantile bounds (`k_lo2 <= 2048`), and a second CUDA graph (`cuda_graph_ref`) for steady-state box-refresh epochs.
- **Exact repulsion to N = 16,384 and `grid_size = None` default (`meridian.py`, `primitives.py`):** Tiled exact repulsion beats 1024×1024 FFT up to N = 16,384 (146.2 vs. 188.5 ms over 650 Phase-B steps on H200 including the 81 periodic eager box refreshes; per plain graph step exact is 224.9 vs. 207.6 µs; PyTorch fallback stays at N ≤ 3,072). Default `grid_size = None` resolves to 1024 on CUDA (removing the 256-cell cap) and 256 (N ≤ 16,384) / 512 (N > 16,384) on CPU (preserving 0.11.0 CPU speed, since CPU has no tiled exact kernel; explicit `grid_size = K` is always honored). On warm-cache single-thread CPU with default settings (N ≤ 3,072), output is bit-identical to 0.11.0 (`max_abs_diff = 0.0`).
- **71-dataset clean sweep:** Overall #1/15 rank improves 3.8763 to 3.8390 (3-seed 3.9256 vs. AnchorMap 4.2669), `knn10` flips (0.4784 vs. 0.4765), median time drops 35.7% (0.425 to 0.274 s, matching AnchorMap's 0.272 s), mean time drops 20.0% (0.527 to 0.422 s), and mean VRAM is lower than AnchorMap (0.391 vs. 0.437 GB).
- **Open constant cliffs remaining:** 3 — `src/meridian/_incremental.py:608-609` (bounded quota clamp), `src/meridian/meridian.py:319,321,375` (Phase-B `c_tail = 0.010`), and `src/meridian/geodesic.py:36` (`MIN_SHEET_MEDIAN_DEG = 4.0`).

---

## Direct-Path Benchmark: 0.11.0 vs 0.12.0 (NVIDIA H200, 5 Warm Repeats)

Measured with default `MERIDIAN(device="cuda", seed=0)` in one idle-GPU session via persistent pipe workers running strictly interleaved repeats (1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.11.0 (s) | Time 0.12.0 (s) | VRAM 0.11.0 (MiB) | VRAM 0.12.0 (MiB) | Recall@15 0.11.0 | Recall@15 0.12.0 | Purity@15 0.11.0 | Purity@15 0.12.0 | Global Sp 0.11.0 | Global Sp 0.12.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST 70K | 0.969 (IQR 0.041) | 0.806 (IQR 0.048) | 2326 | 717 | 0.3966 | 0.3981 | 0.7832 | 0.7829 | 0.8868 | 0.8873 |
| Heart 60K | 0.901 (IQR 0.096) | 0.759 (IQR 0.007) | 2019 | 662 | 0.3397 | 0.3444 | 0.7242 | 0.7247 | 0.7955 | 0.7960 |
| Hierarchical Tree 30K | 0.556 (IQR 0.028) | 0.534 (IQR 0.016) | 1003 | 457 | 0.1723 | 0.1811 | 1.0000 | 1.0000 | 0.9732 | 0.9739 |
| Hydra 22K | 0.490 (IQR 0.010) | 0.495 (IQR 0.045) | 761 | 411 | 0.4080 | 0.4109 | 0.8740 | 0.8740 | 0.9274 | 0.9291 |
| Immune 33K | 0.589 (IQR 0.032) | 0.555 (IQR 0.029) | 1121 | 481 | 0.2824 | 0.2870 | 0.9366 | 0.9364 | 0.9460 | 0.9467 |
| Mammoth | 0.392 (IQR 0.019) | 0.246 (IQR 0.015) | 329 | 190 | 0.8032 | 0.8026 | 0.9621 | 0.9630 | 0.9794 | 0.9817 |
| MNIST Digits 70K | 1.010 (IQR 0.033) | 0.833 (IQR 0.068) | 2326 | 711 | 0.3849 | 0.3858 | 0.9575 | 0.9567 | 0.6515 | 0.6523 |
| Swiss Roll 15K | 0.408 (IQR 0.022) | 0.321 (IQR 0.004) | 490 | 272 | 0.8739 | 0.8816 | 0.9566 | 0.9563 | 0.3872 | 0.3875 |

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, seeds 0–2): 95/102 in 0.12.0 vs. 96/102 in 0.11.0 (0/24 control false triggers on both). The single extra miss is `standard` seed 1 (`alpha` 0.838, `t_sp` 0.9989, `sheet_r2` 0.9866 vs. 0.9906 in 0.11.0); the other 6 are `noise1.0` seeds 0–2, `s_curve` seed 0 (`t_sp` 0.9988, `alpha` 0.5825), and `two_rolls+blobs` seeds 1–2 (roll-1 0.9492 / 0.9387, roll-2 0.9824 / 0.9877).

---

## Independent 21-Dataset Open Benchmark (0.11.0 vs. 0.12.0)

On 21 independent open datasets (NVIDIA H200 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator means (0.11.0 → 0.12.0):** `mean_recall15` 0.6039 → 0.6062, `mean_trust15` 0.9773 → 0.9773, `mean_cont15` 0.9733 → 0.9732, `mean_global_spearman` 0.7850 → 0.7872, `mean_unroll` 0.9837 → 0.9850. Across 3 seeds (paired vs. 0.11.0), `recall15` rises +0.0024 overall (+0.0017 on 11 real sets, +0.0032 on 10 curved sets).
- **Full-evaluator wall time (5 interleaved idle-GPU repeats):** 147.34 s → 142.38 s (faster on 5/5 repeats: 141.92–143.17 s vs. 147.16–148.50 s).
- **Curved-manifold 10-seed stability (0.12.0):** `swiss_aniso_aspect5_15k` 10/10 (0.9932–0.9986), `swiss_multiturn_3p5_15k` 10/10 (0.9931–0.9982), `three_parallel_shells_50d_15k` 10/10 (0.9060–0.9593), `two_rolls_blobs_buckling_5seeds` 10/10 (0.9659–0.9864), `concentric_rings_3d_10k` 0/10 false triggers, `trefoil_knot_3d_10k` 0/10 false triggers.
- **1.3M real mouse brain cells (`10x_mouse_brain_1p3m`, 1,306,127 cells, 5 interleaved repeats):** wall time 4.482 → 3.963 s, peak VRAM 6555 → 2229 MiB, Recall@15 0.1245 → 0.1282, Trust@15 0.9515, Cont@15 0.9375, Global Sp 0.9143, peak 2000×2000 bin 582 → 519.
- **13.9M-cell atlas (3 seeds, mean; medians in parentheses):** wall time 35.7 → 34.4 s (35.9 → 34.6 s), peak VRAM 6,764 → 2,458 MiB (6,766 → 2,459 MiB), peak 2000×2000 bin 34,817 → 34,165 (−1.9%; per seed 23,414→28,717, 33,175→23,502, 47,861→50,275), four-fold power 0.0111 → 0.0111 (0.0069 → 0.0099), `alpha_geo = 0.0` on all 3 seeds.
- **Nulls and invariance (all 5 classes):** Depth: 0/1 false unrolling on 10x Jurkat depth ramp. Shuffle: Zeisel row-shuffle 5× median 0.94250 → 0.93912; CPU/GPU 5× median 0.96404 → 0.96594. Seed: 0/5 unrolling call flips across 5 seeds on Zeisel, Tian 5-class, and PBMC68k (both 0.11.0 and 0.12.0); 0/5 false unrolling on 50D Gaussian; PBMC68k 5-seed Recall@15 SD 5× median 0.00893 → 0.00862. Role-swap: 5-split 50/50 Jurkat median novelty diff 0.06683 → 0.06683, `ref_drift = 0.0`. Structureless 50D Gaussian 64×64 peak (50k / 200k / 400k, 5× median): 1.291 / 1.154 / 1.671 (0.11.0: 1.324 / 1.181 / 1.738); 3-size ladder (50k / 250k / 2M) peak 1024×1024 bin 8 / 14 / 144 (identical to 0.11.0). CPU 4-thread default fit (32-D blobs, 3× interleaved, 0.11.0 → 0.12.0): N = 2,000 3.92 → 3.78 s, N = 12,000 7.57 → 7.61 s, N = 30,000 14.81 → 15.28 s. Wide D = 36,601 (N = 1,000): 0.230 s, 1.017 GB VRAM, finite.
- **Sealed-tier context (measured on 0.10.1; 0.12.0 sealed re-check pending):** On 16 unseen real datasets (0.10.1 vs. AnchorMap 0.2.0), MERIDIAN leads `global_spearman` (0.9011 vs. 0.8854, 15W/0T/1L), ties `recall15` (0.3649 vs. 0.3637), `trust15` (0.9732 vs. 0.9724), `cont15` (0.9654 vs. 0.9666), and `knn_purity15` (0.8731 vs. 0.8734), and trails unweighted `centroid_spearman` (0.8141 vs. 0.8324; 6-study 0.8855 vs. 0.8567). On 21 open datasets (0.10.1), openTSNE leads `trust15` (0.9809), and PyMDE (0.9755), PaCMAP (0.9754), and UMAP (0.9745) edge MERIDIAN on `cont15` (0.9726).

---

## 71-Dataset Benchmark — 0.11.0 vs 0.12.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H200)

MERIDIAN 0.11.0, MERIDIAN 0.12.0 (run on commit `83db7134`, whose `src/` tree is identical on all CUDA `edge_src > 0` datasets to frozen `cb813ded`), and AnchorMap 0.2.0 were evaluated interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; 2,000×32 and 12,000×32 warmup fits per worker) on one NVIDIA H200 (150.1 GB). Centroid Spearman averages over the exact 55 non-null datasets in AnchorMap's published 15-method pool.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.12.0 (s0)** | **3.8390 (#1)** | 4.0775 | 3.5211 (#1) | **0.4888** | **0.4777** | **0.4790** | 0.9575 | 0.9614 | **0.7697** | **0.7369** | 0.8583 | 0.3419 | 0.1247 | 0.286 / 0.431 |
| *MERIDIAN 0.12.0 (3-seed)* | *3.9256 ± 0.0777* | *4.0845* | *3.7137* | *0.4896* | *0.4784* | *0.4797* | *0.9580* | *0.9614* | *0.7689* | *0.7349* | *0.8435* | *0.3406* | *0.1240* | *0.274 / 0.422* |
| MERIDIAN 0.11.0 (s0) | 3.8763 (#1) | 4.1866 | **3.4625 (#1)** | 0.4866 | 0.4757 | 0.4773 | **0.9577** | **0.9615** | 0.7691 | 0.7367 | **0.8619** | 0.3380 | 0.1237 | 0.436 / 0.530 |
| *MERIDIAN 0.11.0 (3-seed)* | *3.9606 ± 0.0771* | *4.1608* | *3.6937* | *0.4873* | *0.4764* | *0.4778* | *0.9582* | *0.9614* | *0.7685* | *0.7350* | *0.8491* | *0.3403* | *0.1240* | *0.425 / 0.527* |
| AnchorMap 0.2.0 (H200 s0) | — | — | — | 0.4831 | 0.4768 | 0.4738 | 0.9573 | 0.9608 | 0.7693 | 0.7208 | 0.8425 | **0.3485** | **0.1289** | **0.283 / 0.308** |
| *AnchorMap 0.2.0 (H200 3-seed)* | *—* | *—* | *—* | *0.4828* | *0.4765* | *0.4737* | *0.9574* | *0.9608* | *0.7702* | *0.7214* | *0.8344* | *0.3471* | *0.1287* | *0.272 / 0.308* |
| AnchorMap 0.2.0 (pub., s0) | 4.2730 (#2) | 4.3521 | 4.1674 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.2973 (#3) | 6.1532 | 4.1561 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.7656 (#4) | 4.8838 | 6.9414 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3507 (#5) | **3.4754 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5612 (#6) | 6.4912 | 8.9878 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.12.0 ranks first of 15 overall (3.8390 vs. AnchorMap 0.2.0's 4.2730) and leads published AnchorMap on **7 of 7** ranking metrics by mean rank at seed 0 (`lcmc_raw`, `knn10`, `trust`, `cont`, `spearman` 53/71 wins, `demap`, `centroid_spearman`). It cuts median wall time by **35.7%** vs. 0.11.0 (0.425 to 0.274 s, matching AnchorMap's 0.272 s), mean time by **20.0%** (0.527 to 0.422 s; faster on 59/71 datasets by median), and mean VRAM by **43.7%** (0.694 to 0.391 GB, mean-of-max 3.936 to 2.325 GB, worst seed 4.849 to 2.325 GB, below AnchorMap's 0.437 GB). **Where AnchorMap 0.2.0 still leads:** K-means ARI (0.3471 vs. 0.3406), Silhouette (0.1287 vs. 0.1240), and 71-dataset mean wall time (0.308 vs. 0.422 s, driven by the largest 50k–100k sets; on 1.3M cells MERIDIAN is 2.2× faster and uses 2.8× less VRAM).

- **Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.12.0 DEMaP 0.9947 and LCMC@10 0.8567 in 0.471 s (0.11.0: 0.9938 / 0.8565 in 0.558 s; AnchorMap 0.2.0: 0.3882 / 0.7867 in 0.319 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.12.0).*

---

## Honest Trade-Offs and Limitations

- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **Large-N (<100k) mean latency and cluster separation vs. AnchorMap:** AnchorMap 0.2.0 retains a lead on 71-dataset mean wall time (0.308 vs. 0.422 s), K-means ARI (0.3471 vs. 0.3406), and Silhouette (0.1287 vs. 0.1240).
- **Megascale two-radius hubness and tight-cluster pile-ups (0.13.0 target):** On a 400k 50D Gaussian atlas, one-way k-NN projection creates a mild central density excess (`maha_r025` ≈ 1.76) from high-dimensional 1-NN hubness. Raising `grid_size` to 1024 lowers 1.3M peak 2000×2000 bin count from 582 to 519 (5× median) and 13.9M 3-seed mean peak bin slightly from 34,817 to 34,165 (−1.9%; 2 of 3 seeds higher: 23,414→28,717, 33,175→23,502, 47,861→50,275); frozen Sinkhorn reweighting and sub-cell spreading are deferred to 0.13.0 because no variant cleared all recall bars without a slight 1.3M Recall@15 dip.
- **CPU default grid resolution:** Because CPU has no tiled exact repulsion kernel, `grid_size = None` keeps 0.11.0's CPU FFT grid (256 for N ≤ 16,384, 512 above), preserving 0.11.0 CPU speed (3.92→3.78 s at 2k, 7.57→7.61 s at 12k, 14.81→15.28 s at 30k, 4 threads) and warm-cache single-thread bit-identity (`max_abs_diff = 0.0`). Frozen-reference `partial_fit()` keeps CPU's 512 default grid (matching 0.11.0). Pass `grid_size = 1024` explicitly to force the larger grid on CPU; note that checkpoints saved by 0.11.0 with an explicit `grid_size = 512` now run CPU joint `partial_fit()` at a true 512 rather than the old 256 cap.
- **Pre-existing noisy smoke test on CUDA:** On `tests/test_density_cap.py::test_structureless_controls_smoke_in_megascale` (`blobs8_voids`, `f4 < 0.45`), CPU passes deterministically, while CUDA shows run-to-run jitter in both releases: on the exact `rng = 123` fixture (10 CUDA repeats), 0.11.0 median is 0.3853 (4/10 ≥ 0.45) and 0.12.0 median is 0.3693 (1/10 ≥ 0.45; an earlier full-suite run on 0.12.0 hit 0.5608); on an earlier 10-repeat exploratory batch (recorded as `same-seed(42)` in `verify_v0120.json`), 0.11.0 median is 0.340 (3/10 ≥ 0.45) and 0.12.0 median is 0.393 (4/10 ≥ 0.45).
- **Heavily noisy Swiss roll (`noise1.0`) and `standard` seed 1:** `noise1.0` stays un-unrolled (`alpha = 0.0`, seeds 0–2) due to point-local thickness; `standard` seed 1 sits at `t_sp = 0.9989`, `sheet_r2 = 0.9866` (slightly below the battery's 0.99 `sheet_r2` check).
- **Novel connected queries:** Use `novelty` / `in_dist_support` diagnostics or `partial_fit(freeze_reference=True)` to separate novel populations.
- **Numeric parity:** PyTorch reference, fused CUDA, and Numba CPU kernels agree within stated tolerances rather than bit-for-bit across hardware.

<details>
<summary>Earlier 0.9.0 megascale, projection, 3D, and OOD benchmarks</summary>

### Megascale, Projection, 3D, and OOD Benchmarks — Measured on 0.9.0 (NVIDIA H100)

*Note: the H100 wall times below for Heart 60k, imbalanced 20k, and Mammoth 3D were recorded on the pre-anchor build whose CUDA graph captured only on the first fit; accuracy numbers are same optimization math, only GPU memory pooling differs to the anchored release.*

| Benchmark | Setting | Wall Time | Peak VRAM | Key Metrics (0.9.0 vs 0.8.0) |
|---|---|---:|---:|---|
| 1D isometric line (k = 15) | `transform()` | — | — | Jump 0.006 vs 0.687; MAE 0.005 vs 0.184; boundary 0.080 vs 0.266 |
| Swiss Roll 15k (atlas 2k) | Pre / post polish | — | — | R15 0.636 / 0.833 (vs 0.572 / 0.812) |
| Real Heart 60k | Direct / 20k / 6k | 1.89 / 1.92 / 1.33 s (0.8.0: 1.73 / 1.64 / 1.47 s) | — | GSp 0.797 / 0.791 / 0.772; R15 0.341 / 0.300 / 0.260 (vs 0.340 / 0.295 / 0.256) |
| Imbalanced 20k × 32 (60:1) | Direct / 2k / 5k | — / 0.97 / 1.21 s | — | GSp 0.856 / 0.844 / 0.846 (0.8.0: 0.881 / 0.852 / 0.847); rare R15 0.849 / 0.889 (vs 0.869 / 0.864); overall R15 0.111 / 0.135 (vs 0.124 / 0.143) |
| Megascale 1M × 50 (20 blobs) | Atlas 200k | 4.73 s | 6.87 GB | GSp 0.7656, R15 0.0424, T15 0.9781, C15 0.9799 (0.8.0 pub.: 3.98 s, 6.47 GB, R15 0.0575) |
| Megascale 10M × 50 (20 blobs) | Atlas 200k | 13.58 s | 6.87 GB | GSp 0.7587, R15 0.0390, T15 0.9776, C15 0.9789 (0.8.0 pub.: 10.69 s, 6.47 GB, R15 0.0087) |
| Sparse CSR 300k × 2,000 | Atlas 100k, uniform noise | 58.23 s | 4.16 GB | Finite fit + `transform()` (0.8.0 pub.: 12.28 s, 3.88 GB) |
| Mammoth 3D (`n_components=3`) | GPU | 1.44 s (0.8.0: 1.99 s) | — | R15 0.857, GSp 0.997 |
| MNIST 70k OOD `transform()` | 5k queries (zero drift) | 0.023 s | — | Exact 0.0 drift, AUROC 0.8971, max novel radius 1.061× ref p99 |


</details>

<details>
<summary>Previous release notes (0.8.0) and ideas reverted in 0.9.0</summary>

### Ideas tested and reverted in 0.9.0
- **Pure patch-subspace global force (without point-to-landmark coupling):** Removing the point-to-landmark term caused heavy-tailed sparse datasets (such as CNAE-9) to lose global structure as outliers drifted under repulsion, so the point-to-landmark term was retained (with exact disconnected-graph masking).
- **Unit d-ball quantile law as default patch target:** Replacing the default `sqrt(D)` / `log1p(sqrt(D / med))` patch target with the unit d-ball quantile law triggered bimodal 3D recall collapse on high-dimensional blobs and circular disc compression on multi-cluster atlases. The default target remains unchanged; the generalized d-ball tables stay in `_macro.py` for opt-in `compression > 0`.
- **Deconvolved cubic SPME repulsion:** On heavily weighted 100:1 atlases, discrete deconvolution introduced a mass-squared self-force that degraded force accuracy. MERIDIAN keeps self-force-free CIC with cached kernel spectra and exact expected diagonal self-energy subtraction.

### 0.8.0 summary
- Native sparse CSR megascale streaming (`fit` and `transform`), chunked float64 normalization for wide dense matrices, and removal of the 1.5M `atlas_size` ceiling.
- Per-chart local intrinsic dimension, tightened 4k hybrid shell, dimensionless self-stopping, and continuous Procrustes-aligned SMACOF scaffold homotopy.
- Float32 CPU chart speedup, compiled `d >= 4` Numba chart kernel, precomputed unit-scale invariance, and unified optimization shared by `fit()` and joint `partial_fit()`.

</details>

---

## Quick Start

```bash
pip install meridian-embed
```

```python
from meridian import MERIDIAN

# Dense array, sparse CSR matrix (including N > atlas_size), or cosine/correlation/precomputed
model = MERIDIAN(metric="euclidean", n_components=2)
Y = model.fit_transform(X)

# Zero-drift inductive projection + calibrated OOD novelty diagnostics
res = model.transform_with_diagnostics(X_query, compute_ift=False)
Y_query, novelty = res["Y"], res["novelty"]

# Drop-in AnnData helper (zero hard scanpy/anndata dependency)
from meridian import embed_anndata
embed_anndata(adata, use_rep="X_pca", key_added="X_meridian")
```

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

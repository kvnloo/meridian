# MERIDIAN (meridian-embed 0.13.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`). It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files, compiled multi-core CPU kernels, and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants. Fixed dimensionless constants are listed in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default 200,000), it switches from all-row optimization to streaming landmark-atlas projection and all-row 512-point local chart refinement.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (not yet re-rendered for 0.13.0; see the 0.13.0 tables below for current timings, VRAM, and accuracy). In panel D, the grey line is a pre-release build before anchoring the CUDA-graph memory pool, not 0.8.0 (whose reserved memory stays flat).*

---

## Highlights in 0.13.0

MERIDIAN 0.13.0 replaces 64 random single-point macro anchors with all soft population patches (up to 384) via the parallel-axis theorem, cutting seed-to-seed variance up to 9×, sharpening null geometry across every size, improving 71-dataset overall rank to **3.7712** (3-seed mean, #1 of 15), and adding backed AnnData `.h5ad` support (PR #10).

- **Whole-patch population landmarks (`_population.py`):** Uses all existing `M_macro` (≤ 384) soft patches `(z_l, v_l)` with the exact parallel-axis distance identity, uniform row weights (`1 / N`), and unweighted patch frequencies paired with cancellation-free 5-moment `float64` standardization `da = e / ((r + r_0)(a + a_0))` (`0/270` thrown points, max gradient ratio 2.49× across 270 stability fits).
- **Streamed weighted histogram CDF and fast kernels (`_opt_cuda.py`, `_cpu.py`):** Uses an exact `float64` stable sort up to 1,048,576 entries and a two-pass `log1p`-warped 2²²-bin weighted histogram CDF above it (32 MiB; 819.5 MiB peak transient build memory, 293.0 MiB held at 200k × 384 in 0.162 s; max |ΔT| = 4.77e-6 on KMNIST). Paired with shared-memory `bary_var_smem`, column-major `pop_grad_cuda`, CSR + shared-memory multi-component kernels, and vectorized 2D `float32` CPU kernels.
- **Hierarchical additive spectral conditioning:** Keeps the full pooled objective (weight 1.0) so disconnected Euclidean clusters preserve ambient distances, and adds proper disconnected or weakly bridged sub-levels scaled by the derived dimensional ratio `(n_c / N)^(1 / (2d))`. Stacked-dataset agreement improves over 0.12.0 (0.8526 vs. 0.8339 mean across four `s10/s50` splits) with smooth 0 → 1 bridge continuity (Δ = −0.0020, SD 0.0033 on 2-comp; Δ = −0.0029, SD 0.0044 on 3-comp). Remaining weight at the depth cap is folded into the current leaf (zero dropped weight; raw sub-level weight sum 1.000 across caps 2, 4, 8, and 16).
- **Backed AnnData (`.h5ad`) support (PR #10):** Supports backed CSR, CSC, and dense AnnData inputs in `fit()`, `transform()`, and `embed_anndata()` with exact 0.0 bit-identical parity on in-memory dense, CSR, CSC, and COO matrices and no hard `anndata` dependency.
- **Tighter stability and lower megascale VRAM:** Centroid Spearman 5-seed SD shrinks on 11 of 12 labeled open datasets (1.2–5.6×), PBMC68k Recall@15 SD shrinks 6.2× (0.00872 to 0.00141), extended unrolling rises from 96/102 to 99/102, 50-D 2M-cell Gaussian peak 2000×2000 bin drops 4.2× (228 to 54; KS 0.1139 to 0.0844; four-fold power rises 0.0357 to 0.0545, well below 0.45), and peak VRAM drops to 1,977 MiB on 1.3M cells and 2,161 MiB on the 13.9M-cell atlas.
- **Open constant cliffs remaining:** 3 — `src/meridian/_incremental.py:608-609` (bounded quota clamp), `src/meridian/meridian.py:344,346,419` (Phase-B `c_tail = 0.010`), and `src/meridian/geodesic.py:36` (`MIN_SHEET_MEDIAN_DEG = 4.0`).

---

## Direct-Path Benchmark: 0.12.0 vs 0.13.0 (NVIDIA H100, 5 Interleaved Repeats)

Measured with default `MERIDIAN(device="cuda", seed=rep)` in one session via persistent pipe workers running strictly interleaved repeats (1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.12.0 (s) | Time 0.13.0 (s) | VRAM 0.12.0 (MiB) | VRAM 0.13.0 (MiB) | Recall@15 0.12.0 | Recall@15 0.13.0 | Purity@15 0.12.0 | Purity@15 0.13.0 | Global Sp 0.12.0 | Global Sp 0.13.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST 70K | 0.882 (IQR 0.045) | 1.159 (IQR 0.050) | 717 | 905 | 0.3994 | 0.3976 | 0.7835 | 0.7846 | 0.8873 | 0.8881 |
| Heart 60K | 0.859 (IQR 0.028) | 0.997 (IQR 0.030) | 662 | 849 | 0.3432 | 0.3411 | 0.7244 | 0.7240 | 0.7932 | 0.7988 |
| Hierarchical Tree 30K | 0.647 (IQR 0.044) | 0.744 (IQR 0.034) | 457 | 503 | 0.1810 | 0.1687 | 1.0000 | 1.0000 | 0.9744 | 0.9760 |
| Hydra 22K | 0.532 (IQR 0.036) | 0.611 (IQR 0.007) | 411 | 418 | 0.4085 | 0.4078 | 0.8747 | 0.8733 | 0.9286 | 0.9268 |
| Immune 33K | 0.665 (IQR 0.080) | 1.114 (IQR 0.072) | 481 | 636 | 0.2871 | 0.2820 | 0.9353 | 0.9364 | 0.9435 | 0.9509 |
| Mammoth | 0.209 (IQR 0.012) | 0.297 (IQR 0.051) | 190 | 234 | 0.8010 | 0.8031 | 0.9604 | 0.9589 | 0.9810 | 0.9815 |
| MNIST Digits 70K | 0.944 (IQR 0.082) | 1.139 (IQR 0.029) | 711 | 901 | 0.3851 | 0.3843 | 0.9580 | 0.9575 | 0.6508 | 0.6584 |
| Swiss Roll 15K | 0.334 (IQR 0.073) | 0.454 (IQR 0.026) | 272 | 371 | 0.8795 | 0.8801 | 0.9576 | 0.9569 | 0.3856 | 0.3870 |

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, seeds 0–2): 99/102 in 0.13.0 vs. 96/102 in 0.12.0 (0/24 control false triggers on both). The only 3 misses in 0.13.0 are `noise1.0` seeds 0–2 (`alpha = 0.0`, heavily noisy Swiss roll); `standard`, `s_curve`, and `two_rolls+blobs` all pass 3/3.

---

## Independent 21-Dataset Open Benchmark (0.12.0 vs. 0.13.0)

On 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator means (0.12.0 → 0.13.0):** `mean_recall15` 0.6060 → 0.6059, `mean_trust15` 0.9772 → 0.9769, `mean_cont15` 0.9732 → 0.9738, `mean_global_spearman` 0.7875 → 0.7919, `mean_unroll` 0.9846 → 0.9938 (misses vs. openTSNE 5 → 4). Across 5 seeds on the 20 non-1.3M sets, mean Recall@15 changes +0.00038 (13/20 wins), Cont@15 +0.00062 (17/20 wins), Trust@15 −0.00060 (8/20 wins), Purity@15 −0.00071 (3/12 wins), Global Sp +0.00193 (+0.00666 on 10 real sets), and Centroid Sp +0.02042 (5-seed SD tighter on 11/12 labeled sets; Tian 5-seed Recall@15 SD rises 0.00061 → 0.00132). Exact full-pool Trust@15 (3 seeds) is flat on KMNIST (+0.000000 vs. probe −0.00230) and flat torus (−0.000264 vs. probe −0.00553).
- **Full-evaluator wall time and memory (5 interleaved repeats):** 128.60 s → 134.29 s (+4.4%; 127.49–133.36 s vs. 134.19–134.99 s); peak VRAM 2224.4 → 1977.6 MiB; peak RSS 27,728.8 → 27,728.8 MiB (identical to 0.1 MiB, reflecting host data loading rather than model footprint).
- **Curved-manifold 10-seed stability (0.13.0):** 40/40 curved sheets unrolled (10/10 each on `swiss_multiturn_3p5_15k`, `swiss_aniso_aspect5_15k`, `two_rolls_blobs_buckling_5seeds`, `three_parallel_shells_50d_15k`) and 0/20 false triggers on `concentric_rings_3d_10k` and `trefoil_knot_3d_10k`.
- **1.3M real mouse brain cells (`10x_mouse_brain_1p3m`, 1,306,127 cells, 5 interleaved repeats, median):** wall time 4.239 → 4.732 s, peak VRAM 2224 → 1977 MiB, Recall@15 0.1324 → 0.1285, Global Sp 0.9157 → 0.9151, peak 2000×2000 bin 425 → 430.
- **13.9M-cell atlas (3 seeds, 13,926,707 cells, mean; medians in parentheses):** wall time 38.9 → 38.1 s (39.0 → 38.1 s), peak VRAM 2461 → 2161 MiB (2461 → 2158 MiB), peak 2000×2000 bin 48,885 → 28,758 (lower in both sessions: −8% in round 1, −41% in round 3; per seed 27,906→26,237, 60,837→40,574, 57,913→19,462), four-fold power 0.0074 → 0.0115, `alpha_geo = 0.0` on all 3 seeds.
- **Nulls and invariance (all 5 classes):** Depth: 0/1 false unrolling on 10× Jurkat depth ramp and 0/3 on synthetic Poisson rising, depth-preserving, and binary rising nulls. Shuffle: Zeisel 5-shuffle mean 0.95565 → 0.97114; CPU/GPU 0.96857 → 0.98345. Seed: 0/5 unrolling call flips across 5 seeds on Zeisel, Tian 5-class, and PBMC68k; 0/5 false unrolling on 50D Gaussian; PBMC68k Recall@15 SD 0.00872 → 0.00141. Role-swap: 5-split 50/50 Jurkat max abs novelty diff 0.25984 → 0.25984, `ref_drift = 0.0`. Structureless (5× median, 50k / 200k / 400k): 50D Gaussian KS 0.0653→0.0482 / 0.0458→0.0428 / 0.1541→0.1027 (aspect 1.003–1.004); 20D uniform disc KS 0.0330→0.0298 / 0.0521→0.0463 / 0.0508→0.0414; 3-size 50-D ladder (50k / 250k / 2M) peak 2000×2000 bin 5→3 / 19→5 / 228→54 (KS 0.0672→0.0479 / 0.0953→0.0352 / 0.1139→0.0844; 2M four-fold power 0.0357 → 0.0545; 250k 0.0495 → 0.0141); intra-run epoch 600→700 rotation drops from 9.9405° / 1.0068° / 14.5374° (0.12.0) to 0.2453° / 0.0722° / 0.0155° (50k / 200k / 400k; 40× / 14× / 938× lower drift). CPU 4-thread default fit (32-D 8 blobs, 3× interleaved, matched Numba cache, median, 0.12.0 → 0.13.0): N = 2,000 4.109 → 4.884 s, N = 12,000 7.204 → 8.423 s, N = 30,000 14.873 → 20.372 s. Wide D = 36,601 (N = 1,000): 0.254 s, finite.

### Independent Sealed-Tier Baseline (Generation 2, Measured on 0.12.0; 0.13.0 Pending)

Evaluated on 28 strictly unseen datasets (18 real including 3 megascale >200k + 10 curved: 6 unrollable scrolls/spirals and 4 non-unrollable + 5 structureless nulls, 0 dataset overlaps). False geodesic activations on 0.12.0: **0 of 27** (0/18 real, 0/4 non-unrollable, 0/5 nulls); 6/6 unrollable sheets reached ≥ 0.90.

| Method | Real R15 (18) | Real T15 (18) | Real C15 (18) | Real GSp (18) | Real DEMaP (18) | Real P15 (16) | Real CSp (16) | Curved Unroll (6) | Curved R15 (10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.12.0 | **0.2808** | 0.9513 | 0.9456 | **0.8391** | **0.7741** | 0.7886 | **0.7635** | **0.9922** | **0.7819** |
| AnchorMap 0.2.0 | 0.2691 | 0.9486 | 0.9439 | 0.8151 | 0.7556 | 0.7862 | 0.7470 | 0.2460 | 0.7304 |
| openTSNE | 0.2785 | **0.9559** | 0.9455 | 0.5106 | 0.5475 | **0.7892** | 0.4850 | 0.4272 | 0.7453 |
| UMAP 0.5.11 | 0.1261 | 0.9454 | 0.9459 | 0.5417 | 0.5893 | 0.7731 | 0.5443 | 0.8483 | 0.6490 |
| PyMDE | 0.1157 | 0.9408 | **0.9504** | 0.5543 | 0.6263 | 0.7692 | 0.4882 | 0.4795 | 0.6167 |
| PaCMAP | 0.1068 | 0.9370 | 0.9373 | 0.5779 | 0.6230 | 0.7720 | 0.6096 | 0.3272 | 0.6112 |
| TriMAP | 0.1077 | 0.9326 | 0.9382 | 0.6171 | 0.6111 | 0.7673 | 0.5961 | 0.2808 | 0.5623 |
| PHATE | 0.0857 | 0.8903 | 0.9305 | 0.6217 | 0.6234 | 0.7341 | 0.5804 | 0.8064 | 0.4539 |
| PCA | 0.0240 | 0.8200 | 0.9145 | 0.7256 | 0.6607 | 0.5480 | 0.6180 | 0.2493 | 0.3465 |

On real datasets, 0.12.0 leads Global Sp, DEMaP, mean R15, and mean CSp, while trailing openTSNE on Trust@15 (0.9513 vs. 0.9559, 1W/0T/17L), PyMDE on Cont@15 (0.9456 vs. 0.9504, 2W/0T/16L, statistically significant), PHATE on K-means ARI (0.2703 vs. 0.3237), and PyMDE on Silhouette (0.0274 vs. 0.1205). Note: null silhouette figures (~0.334 / 0.383) reported in the baseline appendix are from simulated controls, and on the earlier 16-dataset Generation 1 sealed tier 0.12.0 cut mean GPU VRAM by 51.3% vs. 0.10.1 (837.1 to 407.3 MiB) with accuracy parity (0W/16T/0L on every headline metric at ±0.005) and 0/16 false unrolls.

---

## 71-Dataset Benchmark — 0.12.0 vs 0.13.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.12.0, MERIDIAN 0.13.0, and AnchorMap 0.2.0 were evaluated interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; 2,000×32 and 12,000×32 warmup fits per worker) on one NVIDIA H100 (80 GB HBM3). Centroid Spearman averages over the exact 55 non-null datasets in AnchorMap's published 15-method pool. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.13.0 (s0) | **3.7563 (#1)** | 3.9894 | **3.4454 (#1)** | **0.4898** | **0.4785** | **0.4799** | **0.9577** | **0.9618** | 0.7688 | **0.7373** | 0.8525 | 0.3364 | 0.1258 | 0.400 / 0.600 |
| *MERIDIAN 0.13.0 (3-seed)* | *3.7712 ± 0.0137* | *4.0282* | *3.4286* | *0.4896* | *0.4785* | *0.4796* | *0.9579* | *0.9618* | *0.7680* | *0.7364* | *0.8537* | *0.3368* | *0.1249* | *0.365 / 0.591* |
| MERIDIAN 0.12.0 (s0) | 3.8529 (#1) | 4.1021 | 3.5205 (#1) | 0.4887 | 0.4775 | 0.4792 | 0.9576 | 0.9615 | 0.7701 | 0.7371 | **0.8568** | 0.3399 | 0.1238 | 0.304 / 0.487 |
| *MERIDIAN 0.12.0 (3-seed)* | *3.9464 ± 0.0810* | *4.1279* | *3.7043* | *0.4894* | *0.4782* | *0.4797* | *0.9580* | *0.9613* | *0.7692* | *0.7352* | *0.8469* | *0.3387* | *0.1237* | *0.300 / 0.484* |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4830 | 0.4765 | 0.4736 | 0.9573 | 0.9607 | **0.7711** | 0.7222 | 0.8427 | **0.3452** | **0.1270** | **0.299** / **0.337** |
| *AnchorMap 0.2.0 (H100 3-seed)* | *—* | *—* | *—* | *0.4827* | *0.4764* | *0.4736* | *0.9574* | *0.9607* | *0.7709* | *0.7219* | *0.8387* | *0.3464* | *0.1278* | *0.302 / 0.334* |
| AnchorMap 0.2.0 (pub., s0) | 4.3029 (#2) | 4.3803 | 4.1997 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3174 (#3) | 6.1532 | 4.2030 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.7884 (#4) | 4.9120 | 6.9569 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3407 (#5) | **3.4613 (#1)** | 10.1799 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5718 (#6) | 6.5053 | 8.9939 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.13.0 ranks first of 15 overall (3.7563 vs. AnchorMap 0.2.0's 4.3029; 3-seed 3.7712 ± 0.0137 vs. 0.12.0's 3.9464 ± 0.0810, 5.9× tighter SD) and sweeps published AnchorMap on **7 of 7** ranking metrics by mean rank at seed 0. Mean GPU VRAM is 0.425 GB (vs. 0.391 GB in 0.12.0, still below AnchorMap's 0.438 GB; max VRAM tied at 2.325 GB). **Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.13.0 DEMaP 0.9955 and LCMC@10 0.8574 in 0.687 s (0.12.0: 0.9947 / 0.8560 in 0.531 s; AnchorMap 0.2.0: 0.3902 / 0.7864 in 0.344 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.13.0).*

---

## Honest Trade-Offs and Limitations

- **Latency vs. 0.12.0 and AnchorMap (evaluating up to 6× more macro landmarks):** Replacing 64 single points with up to 384 soft patches raises 71-dataset 3-seed mean GPU wall time from 0.484 to 0.591 s (median 0.300 to 0.365 s; AnchorMap 0.334 / 0.302 s), full 21-dataset eval from 128.60 to 134.29 s (+4.4%), 1.3M mouse brain from 4.239 to 4.732 s, and CPU 4-thread fit (32-D 8 blobs, `L = 260` vs. `64`) by 1.17–1.37×. Also note: the 0.12.0 exact-repulsion crossover timing (146.2 vs. 188.5 ms at N = 16,384 including 81 refreshes) was measured on an NVIDIA H100 (previously mislabeled H200); on H100 fresh subprocesses, N = 10k–24k sits right near that `O(N^2)` crossover (0.68–0.97× vs. single-process 0.11.0).
- **Additive multi-level Recall@15 trade on strongly disconnected graphs:** On `hier_tree_30k` (57 disconnected components) and `immune_33k` (2 disconnected components plus 1 internal weak bridge, 3 levels), adding the `(n_c / N)^(1/(2d))` sub-level lifts Global Sp (+0.0016 and +0.0074) while trading Recall@15 (−0.0123 and −0.0051). On 1.3M mouse brain, Recall@15 shifts 0.1324 → 0.1285 (peak VRAM drops 2,224 → 1,977 MiB). On `two_rolls_blobs_buckling_5seeds` (5 seeds), Global Sp dips −0.0262 while `unroll` rises 0.9755 → 0.9878.
- **Cluster separation vs. AnchorMap:** AnchorMap 0.2.0 retains a lead on 71-dataset 3-seed K-means ARI (0.3464 vs. 0.3368) and Silhouette (0.1278 vs. 0.1249).
- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **CPU default grid resolution and warm Numba cache:** Because CPU has no tiled exact repulsion kernel, `grid_size = None` keeps 256 (N ≤ 16,384) / 512 (N > 16,384) in `_run_optimization` and 512 in frozen-reference `partial_fit()`. Single-thread CPU repeat determinism (`max_abs_diff = 0.0`) holds on a warm Numba disk cache; the initial process populating an empty Numba cache can differ slightly from later warm-cache runs.
- **Noisy CUDA smoke tests:** On `blobs8_voids` (`f4 < 0.45`, 10 interleaved CUDA repeats), 0.13.0 drops flares from 5/10 (0.12.0, median 0.4325) to 1/10 (median 0.2899; a single full-suite CUDA run hit `f4 = 0.483`, while CPU passes 3/3). On `test_v090_cuda_graph_mesh_parity_and_multigpu` (8 symmetric 16D blobs), graph-vs-eager matches graph-vs-graph (0.9878 vs. 0.9875), while occasional symmetric-blob swaps pass 6/10 repeats at the 0.95 threshold. On `tests/test_metrics_anndata.py:98` (sparse CSR vs. dense cosine on CUDA at 90 epochs, untouched threshold 0.999), 0.12.0 passes 10/10 (min 0.99974) while 0.13.0 passes 2/10 (min 0.99551, median 0.99741), matching 0.13.0 dense-vs-dense CUDA repeat jitter on the identical tensor (1/10, min 0.99535, median 0.99608); CUDA 50-epoch sparse-vs-dense is 1.000000 (5/5) and CPU 90-epoch is 1.000000 (no sparse bug; deterministic CUDA reduction is tracked for 0.14.0).
- **Null-control VRAM/wall time and sample-weight skew:** At N = 50k (below `atlas_size`), storing the larger `384`-patch target raises Gaussian/disc/ladder50d peak VRAM (606.0→742.1 / 520.4→668.4 / 607.0→742.1 MiB) and wall time (+8.7% to +20.9% on 9/9 sizes, e.g., Gaussian 400k 3.784→4.191 s, disc 400k 2.996→3.460 s; 50-D 2M ladder four-fold power rises 0.0357→0.0545 while peak bin drops 228→54 and KS drops 0.1139→0.0844). Under 1000:1 sample-weight skew on random halves, Denyer improves (`G_light` 0.7749→0.7853, `G_all` 0.8389→0.8427) while Zeisel dips slightly (0.7908→0.7829, 0.8500→0.8392; on the 2-class Zeisel subset: 0.458→0.574 at 10×, 0.209→0.188 at 100×, 0.180→0.160 at 1000×).
- **Megascale hubness:** On a 400k 50D Gaussian atlas, whole-patch landmarks lower `maha_r025` from 1.845 to 1.367 without changing projection; damped Sinkhorn projection reweighting is deferred to 0.14.0.
- **Heavily noisy Swiss roll (`noise1.0`):** `noise1.0` stays un-unrolled (`alpha = 0.0`, seeds 0–2) due to point-local thickness.
- **Novel connected queries:** Use `transform_with_diagnostics()` (`novelty` / `in_dist_support`) or `partial_fit(freeze_reference=True)` to separate novel populations.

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

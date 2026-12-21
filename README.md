# MERIDIAN (meridian-embed 0.14.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`). It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants. Fixed dimensionless constants are listed in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default 200,000), it switches from all-row optimization to streaming landmark-atlas projection and all-row 512-point local chart refinement.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (not yet re-rendered for 0.14.0; see the 0.14.0 tables below for current timings, VRAM, and accuracy). In panel D, the grey line is a pre-release build before anchoring the CUDA-graph memory pool, not 0.8.0 (whose reserved memory stays flat).*

---

## Highlights in 0.14.0

MERIDIAN 0.14.0 recovers the GPU speed overhead introduced in 0.13.0 across every scale (8/8 direct benchmarks 9–18% faster, 71-dataset 3-seed mean 0.561 → 0.506 s, 1.3M cells 4.692 → 4.241 s), eliminates CUDA 90-epoch repeat jitter (10/10 dense-dense and dense-sparse), and adds frozen `k_shell` symmetric-damped Sinkhorn projection balancing for megascale atlases (`N > atlas_size`).

- **Fused GPU population kernels and faster target build (`_opt_cuda.py`, `_population.py`, `meridian.py`):** Fuses patch centroid and parallel-axis variance into 1-pass `float64` shared-memory `bary_moments_cuda` (2.86× faster at 200k × 384), precomputes constant `(sw, sb)` for 3-moment warp-shuffle `pop_stats` (96.5% of the HBM3 read floor), fuses `pt_w` accumulation into shared-memory CSR multi-component kernels, batches multi-component exact sorts, switches `_build_single_target` to shift-centered GEMM, uses CPU subset `scipy.linalg.eigh` with a vectorized Fiedler Cheeger sweep, and skips redundant CSR copies on single-chunk sparse inputs.
- **Exact CUDA 90-epoch repeatability at zero per-step cost (`primitives.py`, `meridian.py`):** Upgrading once-per-fit `lm_mass` and `_lm_cnt` accumulation from `float32` `scatter_add_` to `float64` removes atomic-order noise before `burer_monteiro_init`, lifting 90-epoch CUDA cosine repeatability from 1/10 → 10/10 (dense-dense, min 0.999956), 4/10 → 10/10 (dense-sparse, min 0.999958), and 2/10 → 10/10 (scale invariance > 0.999).
- **Frozen `k_shell` symmetric-damped Sinkhorn atlas balancing (`_atlas.py`, `ood.py`):** On megascale atlases (`N > atlas_size` only; `N ≤ atlas_size` is untouched), fits a `float64` log-domain Sinkhorn dual potential `f` once on the already-computed `k_shell` atlas graph (zero extra k-NN, ~60 ms; isolated atoms stay exact 0.0) and applies damped 1-pass square-root marginal scaling `p_{j|q} ∝ K_{qj} exp(+0.5 f_j)` at projection time while keeping OOD novelty strictly on raw distances (runs up to 30 iterations; cleared automatically if `partial_fit()` rebuilds the reference atlas). Cuts 400k 50D Gaussian KS 3.5× (0.1007 → 0.0286), 2M 50D peak bin 1.9× (43 → 23; KS 0.0832 → 0.0447), and 13.9M atlas peak bin across two independent sessions (−6% and −39%) while lifting 1.3M mouse brain Recall@15 (0.1272 → 0.1298) at zero 13.9M wall-time overhead.
- **Open non-derived / cliff constants remaining:** 4 — `src/meridian/_incremental.py:610-611` (bounded quota clamp), `src/meridian/meridian.py:354,356,439` (Phase-B `c_tail = 0.010`), `src/meridian/geodesic.py:36` (`MIN_SHEET_MEDIAN_DEG = 4.0`), and `src/meridian/ood.py:337` (Sinkhorn damping exponent `0.5`, smooth non-derived dial).

---

## Direct-Path Benchmark: 0.13.0 vs 0.14.0 (NVIDIA H100, 5 Interleaved Repeats)

Measured with default `MERIDIAN(device="cuda", seed=rep)` in one session via persistent pipe workers running strictly interleaved repeats (1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.13.0 (s) | Time 0.14.0 (s) | VRAM 0.13.0 (MiB) | VRAM 0.14.0 (MiB) | Recall@15 0.13.0 | Recall@15 0.14.0 | Purity@15 0.13.0 | Purity@15 0.14.0 | Global Sp 0.13.0 | Global Sp 0.14.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST 70K | 1.142 (IQR 0.036) | 1.034 (IQR 0.059) | 905 | 906 | 0.3982 | 0.3972 | 0.7834 | 0.7840 | 0.8877 | 0.8880 |
| Heart 60K | 1.060 (IQR 0.030) | 0.964 (IQR 0.018) | 849 | 852 | 0.3423 | 0.3420 | 0.7252 | 0.7249 | 0.7986 | 0.7979 |
| Hierarchical Tree 30K | 0.856 (IQR 0.037) | 0.704 (IQR 0.005) | 503 | 505 | 0.1694 | 0.1683 | 1.0000 | 1.0000 | 0.9763 | 0.9759 |
| Hydra 22K | 0.729 (IQR 0.075) | 0.612 (IQR 0.010) | 418 | 419 | 0.4090 | 0.4094 | 0.8734 | 0.8735 | 0.9273 | 0.9273 |
| Immune 33K | 1.142 (IQR 0.111) | 0.979 (IQR 0.025) | 636 | 637 | 0.2815 | 0.2815 | 0.9359 | 0.9352 | 0.9510 | 0.9510 |
| Mammoth | 0.312 (IQR 0.029) | 0.285 (IQR 0.009) | 234 | 234 | 0.8029 | 0.8025 | 0.9605 | 0.9592 | 0.9816 | 0.9816 |
| MNIST Digits 70K | 1.142 (IQR 0.022) | 1.021 (IQR 0.020) | 901 | 902 | 0.3846 | 0.3837 | 0.9582 | 0.9575 | 0.6592 | 0.6585 |
| Swiss Roll 15K | 0.410 (IQR 0.012) | 0.367 (IQR 0.062) | 371 | 371 | 0.8792 | 0.8802 | 0.9566 | 0.9568 | 0.3870 | 0.3870 |

All 8 of 8 direct benchmarks run 9–18% faster in 0.14.0 with accuracy parity across every metric. Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in both 0.13.0 and 0.14.0 (0 false triggers on controls).

---

## Independent 21-Dataset Open Benchmark (0.13.0 vs. 0.14.0)

On 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator means (0.13.0 → 0.14.0, 5-repeat median):** `mean_recall15` 0.6059 → 0.6057, `mean_trust15` 0.9770 → 0.9771, `mean_cont15` 0.9738 → 0.9737, `mean_global_spearman` 0.7920 → 0.7919, `mean_unroll` 0.9938 → 0.9939 (misses vs. openTSNE median 4 → 4, mean 3.8 → 3.6). Across 5 seeds on the 20 non-1.3M sets, all metrics stay at exact zero-math-change parity (Recall@15 −0.00019, Trust@15 −0.00003, Cont@15 +0.00005, Global Sp +0.00007, Purity@15 +0.00001, Centroid Sp +0.00100; 0/50 real false unrolls).
- **Full-evaluator wall time and memory (5 interleaved repeats):** 143.75 s → 141.84 s (faster on 5/5 repeats: 142.49–148.11 s vs. 140.13–143.13 s); peak VRAM 1977.6 → 1977.6 MiB; peak RSS 21079.0 → 21135.0 MiB (+56 MiB from `float64` moment buffers and atlas dual vector).
- **Curved-manifold 10-seed stability (0.14.0):** 40/40 curved sheets unrolled (10/10 each on `swiss_multiturn_3p5_15k`, `swiss_aniso_aspect5_15k`, `two_rolls_blobs_buckling_5seeds`, `three_parallel_shells_50d_15k`) and 0/20 false triggers on `concentric_rings_3d_10k` and `trefoil_knot_3d_10k`.
- **1.3M real mouse brain cells (`10x_mouse_brain_1p3m`, 1,306,127 cells, 5 interleaved repeats, median):** wall time 4.692 → 4.241 s (−9.6%), peak VRAM 1977 → 1977 MiB, Recall@15 0.1272 → 0.1298, Trust@15 0.9529 → 0.9514, Cont@15 0.9380 → 0.9367, Global Sp 0.9151 → 0.9138, p99 2000×2000 bin 41.0 → 36.0, peak bin 469 → 480.
- **13.9M-cell atlas (3 seeds, 13,926,707 cells, mean; medians in parentheses):** wall time 38.61 → 37.94 s (38.34 → 37.88 s; faster on 3/3 seeds), peak VRAM 2167 → 2173 MiB (2172 → 2172 MiB), peak 2000×2000 bin 48,882 → 29,924 (lower across two independent sessions: −6% on 2/3 seeds and −39% on 3/3 seeds [35,070→19,106, 59,367→23,557, 52,210→47,109], within high seed-to-seed spread), four-fold power 0.0114 → 0.0104, `alpha_geo = 0.0` on all 3 seeds.
- **Nulls and invariance (all 5 classes):** Depth: 0/1 false unrolling on 10× Jurkat depth ramp and 0/3 on synthetic Poisson rising, depth-preserving, and binary rising nulls. Shuffle: Zeisel 5-shuffle mean 0.97659 → 0.97468; CPU/GPU 0.98218 → 0.98390. Seed: 0/5 unrolling call flips across 5 seeds on all 10 real datasets; 0/5 false unrolling on 50D Gaussian; PBMC68k Recall@15 SD 0.00134 → 0.00098. Role-swap: 5-split 50/50 Jurkat max abs novelty diff 0.313204 → 0.313204, `ref_drift = 0.0`; Zeisel LOCO OOD AUROC 0.9508 → 0.9508. Structureless (5× median, 50k / 200k / 400k; all 9/9 sizes 5–15% faster): 50D Gaussian KS 0.0487→0.0474 / 0.0427→0.0432 / 0.1007→0.0286 (aspect 1.001–1.002); 20D uniform disc KS 0.0295→0.0295 / 0.0459→0.0459 / 0.0420→0.0417; 3-size 50-D ladder (50k / 250k / 2M) peak 2000×2000 bin 4→4 / 5→5 / 43→23 (KS 0.0476→0.0485 / 0.0354→0.0336 / 0.0832→0.0447); intra-run epoch 600→700 rotation 0.1076° / 0.3039° / 0.0555° → 0.3004° / 0.1672° / 0.2223° (50k / 200k / 400k). CPU 4-thread default fit (32-D 8 blobs, 3× interleaved, matched Numba cache, mean, 0.13.0 → 0.14.0): N = 2,000 4.041 → 4.217 s, N = 12,000 8.454 → 8.824 s, N = 30,000 18.940 → 19.357 s. Wide D = 36,601 (N = 120): 0.2058 s, finite.

### Independent Sealed-Tier Evaluation (Generation 2: 0.13.0 Slot 1/6 Complete; 0.14.0 Pending)

Evaluated on 28 strictly unseen datasets (18 real including 3 megascale >200k + 10 curved: 6 unrollable scrolls/spirals and 4 non-unrollable + 5 structureless nulls, 0 dataset overlaps). On Slot 1/6, 0.13.0 achieved parity with live 0.12.0 across 12 of 15 quality metrics (0/15 two-sample bootstrap strikes), with nominal 95% bootstrap gains on real DEMaP (+0.0030, 12W/1T/5L) and curved unrolling (+0.0043, 6/6 ≥ 0.90), a nominal loss on curved Trust@15 (−0.0003), and **0 of 27** false geodesic activations (0/18 real, 0/4 non-unrollable, 0/5 nulls). Open-tier Global Sp (+0.0093 → +0.0023) and Centroid Sp (+0.0264 → +0.0044) gains attenuated 4–6× on the sealed tier, while 0.13.0 added cold wall-time overhead (+1.83 s real, +1.41 s curved) that 0.14.0 directly targets.

| Method | Real R15 (18) | Real T15 (18) | Real C15 (18) | Real GSp (18) | Real DEMaP (18) | Real P15 (16) | Real CSp (16) | Curved Unroll (6) | Curved R15 (10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.13.0 | **0.2816** | 0.9507 | 0.9459 | **0.8408** | **0.7767** | 0.7885 | **0.7643** | **0.9965** | 0.7798 |
| MERIDIAN 0.12.0 | 0.2801 | 0.9512 | 0.9458 | 0.8385 | 0.7737 | 0.7886 | 0.7598 | 0.9922 | **0.7812** |
| AnchorMap 0.2.0 | 0.2691 | 0.9486 | 0.9439 | 0.8151 | 0.7556 | 0.7862 | 0.7470 | 0.2460 | 0.7304 |
| openTSNE | 0.2785 | **0.9559** | 0.9455 | 0.5106 | 0.5475 | **0.7892** | 0.4850 | 0.4272 | 0.7453 |
| UMAP 0.5.11 | 0.1261 | 0.9454 | 0.9459 | 0.5417 | 0.5893 | 0.7731 | 0.5443 | 0.8483 | 0.6490 |
| PyMDE | 0.1157 | 0.9408 | **0.9504** | 0.5543 | 0.6263 | 0.7692 | 0.4882 | 0.4795 | 0.6167 |
| PaCMAP | 0.1068 | 0.9370 | 0.9373 | 0.5779 | 0.6230 | 0.7720 | 0.6096 | 0.3272 | 0.6112 |
| TriMAP | 0.1077 | 0.9326 | 0.9382 | 0.6171 | 0.6111 | 0.7673 | 0.5961 | 0.2808 | 0.5623 |
| PHATE | 0.0857 | 0.8903 | 0.9305 | 0.6217 | 0.6234 | 0.7341 | 0.5804 | 0.8064 | 0.4539 |
| PCA | 0.0240 | 0.8200 | 0.9145 | 0.7256 | 0.6607 | 0.5480 | 0.6180 | 0.2493 | 0.3465 |

On real datasets, 0.13.0 ranks #1 across all 8 incumbents on Global Sp, DEMaP, mean R15, and mean CSp, while trailing openTSNE on Trust@15 (0.9507 vs. 0.9559), PyMDE on Cont@15 (0.9459 vs. 0.9504, statistically significant), PHATE on K-means ARI (0.2634 vs. 0.3237), and PyMDE on Silhouette (0.0235 vs. 0.1205). On curved datasets, 0.13.0 ranks #1 on mean Cont@15 (0.9984), R15 (0.7798), DEMaP (0.7844), and unrolling (0.9965). Note: null silhouette figures (~0.334 / 0.383) reported in the baseline appendix are from simulated controls, and on the earlier 16-dataset Generation 1 sealed tier 0.12.0 cut mean GPU VRAM by 51.3% vs. 0.10.1 (837.1 to 407.3 MiB) with accuracy parity.

---

## 71-Dataset Benchmark — 0.13.0 vs 0.14.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.13.0, MERIDIAN 0.14.0, and AnchorMap 0.2.0 were evaluated interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; 2,000×32 and 12,000×32 warmup fits per worker) on one NVIDIA H100 (80 GB HBM3). Centroid Spearman averages over the exact 55 non-null datasets in AnchorMap's published 15-method pool. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.14.0 (s0) | 3.7874 (#1) | 4.0106 | 3.4898 (#1) | 0.4896 | 0.4784 | **0.4799** | **0.9576** | **0.9618** | 0.7675 | 0.7363 | 0.8481 | 0.3408 | 0.1261 | 0.317 / 0.514 |
| *MERIDIAN 0.14.0 (3-seed)* | *3.7715 ± 0.0202* | *4.0340* | *3.4214* | *0.4897* | *0.4786* | *0.4798* | *0.9580* | *0.9618* | *0.7676* | *0.7360* | *0.8542* | *0.3362* | *0.1251* | *0.329 / 0.506* |
| MERIDIAN 0.13.0 (s0) | **3.7200 (#1)** | 3.9683 | **3.3889 (#1)** | **0.4897** | **0.4785** | 0.4797 | **0.9576** | **0.9618** | 0.7686 | **0.7373** | **0.8568** | 0.3393 | 0.1260 | 0.367 / 0.559 |
| *MERIDIAN 0.13.0 (3-seed)* | *3.7555 ± 0.0320* | *4.0423* | *3.3732* | *0.4896* | *0.4785* | *0.4797* | *0.9580* | *0.9618* | *0.7679* | *0.7363* | *0.8581* | *0.3376* | *0.1251* | *0.366 / 0.561* |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4828 | 0.4765 | 0.4736 | 0.9575 | 0.9604 | **0.7695** | 0.7209 | 0.8383 | **0.3468** | **0.1271** | **0.293** / **0.321** |
| *AnchorMap 0.2.0 (H100 3-seed)* | *—* | *—* | *—* | *0.4827* | *0.4765* | *0.4736* | *0.9574* | *0.9605* | *0.7701* | *0.7209* | *0.8385* | *0.3444* | *0.1276* | *0.294 / 0.320* |
| AnchorMap 0.2.0 (pub., s0) | 4.3003 (#2) | 4.3768 | 4.1983 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3168 (#3) | 6.1602 | 4.1923 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.7838 (#4) | 4.9085 | 6.9508 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3413 (#5) | **3.4542 (#1)** | 10.1907 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5632 (#6) | 6.4947 | 8.9878 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.14.0 ranks first of 15 overall (3-seed 3.7715 ± 0.0202 vs. AnchorMap 0.2.0's 4.3020) and sweeps published AnchorMap on **7 of 7** ranking metrics by mean rank at seed 0, while cutting 3-seed mean wall time 10% vs. 0.13.0 (0.561 → 0.506 s; median 0.366 → 0.329 s). Mean GPU VRAM is 0.432 GB (vs. 0.425 GB in 0.13.0, still below AnchorMap's 0.438 GB; max VRAM tied at 2.325 GB). **Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.14.0 DEMaP 0.9955 and LCMC@10 0.8576 in 0.526 s (0.13.0: 0.9955 / 0.8579 in 0.585 s; AnchorMap 0.2.0: 0.3887 / 0.7883 in 0.320 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.14.0).*

---

## Honest Trade-Offs and Limitations

- **Remaining speed gap vs. AnchorMap and CPU 4-thread jitter:** On 71 datasets, 0.14.0 cuts 3-seed mean GPU wall time from 0.561 to 0.506 s (median 0.366 to 0.329 s), still slower than AnchorMap 0.2.0 (0.320 / 0.294 s) because MERIDIAN evaluates up to 384 soft patches plus per-chart refinement. On 3-repeat CPU 4-thread blobs (`2k/12k/30k`), mean wall time sits 2–4% above 0.13.0 (4.041→4.217, 8.454→8.824, 18.940→19.357 s; frozen `partial_fit` 5.54→5.83 s, joint 1.37→1.34 s) and `eval_full` host peak RSS ticks +56 MiB (21,079 → 21,135 MiB).
- **Megascale Sinkhorn trade-offs (`N > atlas_size`):** On 1.3M mouse brain, Sinkhorn lifts Recall@15 (0.1272 → 0.1298) and cuts p99 density (41.0 → 36.0) while trading a small dip in Trust@15 (0.9529 → 0.9514), Cont@15 (0.9380 → 0.9367), and Global Sp (0.9151 → 0.9138), and median peak bin ticks 469 → 480 (5-repeat mean drops 474.6 → 444.4). On toy-small `atlas_size = 2,000` (10% of 20k imbalanced blobs, where `k_shell = 60` spans 6× a 10-atom rare cluster), rare-cluster Recall@15 dips 0.3344 → 0.3269, while `atlas_size = 5,000` rises 0.3154 → 0.3171.
- **Sample-weight skew (1000:1 on random halves, single-run):** All four `skew1000` scores tick down slightly vs. 0.13.0 (`denyer` `G_light` 0.7879→0.7871, `G_all` 0.8473→0.8430; `zeisel` `G_light` 0.7836→0.7789, `G_all` 0.8400→0.8367).
- **Cluster separation vs. AnchorMap:** AnchorMap 0.2.0 retains a lead on 71-dataset 3-seed K-means ARI (0.3444 vs. 0.3362) and Silhouette (0.1276 vs. 0.1251).
- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **CPU default grid resolution and warm Numba cache:** Because CPU has no tiled exact repulsion kernel, `grid_size = None` keeps 256 (N ≤ 16,384) / 512 (N > 16,384) in `_run_optimization` and 512 in frozen-reference `partial_fit()`. Single-thread CPU repeat determinism (`max_abs_diff = 0.0`) holds on a warm Numba disk cache; the initial process populating an empty Numba cache can differ slightly from later warm-cache runs.
- **CUDA smoke tests:** `tests/test_metrics_anndata.py:98` (sparse vs. dense cosine) and `:58` (scale invariance) now pass 10/10 on CUDA (min 0.999956 / 0.999958) and `test_v090_cuda_graph_mesh_parity_and_multigpu` passes 8/10 repeats (`g-e == g-g`). On `test_structureless_controls_smoke_in_megascale` (`blobs8_voids`, `f4 < 0.45`), occasional single-seed CUDA flares still occur (1/192 failure in full CUDA+CPU pytest; CPU-4T CI passes 155/155 with 0 failures).
- **Heavily noisy Swiss roll (`noise1.0`):** `noise1.0` stays un-unrolled (`alpha = 0.0`) due to point-local thickness.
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

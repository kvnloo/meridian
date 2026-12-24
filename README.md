# MERIDIAN (meridian-embed 0.17.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants; fixed dimensionless constants and sweeps are listed in [`docs/design-constants.md`](docs/design-constants.md).

> Above `atlas_size` (default 200,000), it switches to streaming landmark-atlas projection with frozen Sinkhorn balancing and all-row 512-point chart refinement.

> Both `fit()` and joint `partial_fit(freeze_reference=False)` share the whole-patch population objective; only `metric="precomputed"` and opt-in `compression > 0` use the legacy 64-anchor path. Geodesic unrolling runs for `n_components == 2` only (with selective parent splitting when `alpha_geo > 0`), and CPU fits use IVF k-NN when `len(centroids) > n_probe`.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (see the 0.17.0 tables below for current timings, VRAM, and accuracy). Panel D grey line is a pre-release build before anchoring the CUDA-graph pool, not 0.8.0.*

---

## Highlights in 0.17.0

MERIDIAN 0.17.0 adds operator-consistent soft-barycenter patch distances, retires the bounded-joint reservoir clamp with zero-constant Horvitz-Thompson weights (open non-derived constants 3 → 2), fixes old-cell placement on large streaming updates, and hardens frozen `partial_fit` against outliers.

- **Operator-consistent soft-barycenter patch centers (`meridian.py`, `_incremental.py`):** Blends hard Voronoi `macro_centroids` (`w_iso`) with `mass_pt`-weighted 4-NN soft barycenters (`1 - w_iso`), moving 71-dataset 3-seed Overall Rank 3.6074 → 3.5913 (within ±0.02–0.03 seed spread), Local 3.7218 → 3.7066, and Global 3.4547 → 3.4377.
- **Capacitated transport, 2-stratum HT & closed-form bilateral MLS warp (`primitives.py`, `_incremental.py`, `megascale.py`):** Retires `[cap // 10, cap // 2]` with zero new cliffs (Bessel-corrected gate), cutting ENRICH splits 14× by added-batch radius (~5× wider-batch/map radius), lifting Mouse rare-10 purity 0.422→0.647, and curing the capped 47.5k+2.5k 2-D 50k Gauss halo.
- **Joint-update re-projection, Sinkhorn refit & scaled step limit (`_incremental.py`):** First-crossing updates re-project cached old cells directly against the updated atlas (driving Heart/Placozoan 95% old-cell R15 gains); capped joint updates refit Sinkhorn weights (driving 50k Gauss KS & 2.5k+47.5k halo gains) and scale relaxation steps from 160 up to 700 with new-point share.
- **Quantile-bounded `_FrozenRefField2D` grid domain (`_incremental.py`):** Sizes the FFT box from the union of `Y_ref` and `Y_new` quantiles (`q = 0.001`), protecting against reference outliers and new batches >= ~1,000 rows (tiny batches < 1,000 rows behave like 0.16.1; zero OOD rebuild storms; warm-cache 1k+300 CPU-1T frozen `partial_fit` 0.511 → 0.526 s).
- **Exact-duplicate float32 guard (`ood.py`, PR #19 by `@kvnloo`):** Preserves merged community PR #19 across `euclidean`, `cosine`, `correlation`, and sparse inputs, plus float64 KDE summation (`ood.py:393`) for exact duplicate-swap symmetry.
- **Remaining non-derived constants (2, down from 3 in 0.16.1):** `meridian.py:369,371,454` (with duplicate tail term at `_incremental.py:363`) and `geodesic.py:500`; the bounded-joint reservoir clamp is eliminated with zero new constants.

<details>
<summary>Constructor arguments and fixed defaults (<code>MERIDIAN.__init__</code>)</summary>

All benchmarks use default `MERIDIAN()` with zero per-dataset tuning. For advanced workflows, the full constructor exposes these arguments with fixed defaults:

| Argument | Default | Role |
|---|---|---|
| `n_components` | 2 | Output embedding dimension (2, 3, or general d) |
| `n_neighbors` | 15 | Local neighborhood scale k |
| `metric` | `"euclidean"` | `"euclidean"`, `"cosine"`, `"correlation"`, or `"precomputed"` |
| `n_epochs` | 700 | Maximum optimization epochs (self-stops at relative velocity < 5e-4) |
| `gamma_macro` | 1.0 | Global multi-scale objective weight |
| `early_exag` | 12.0 | Phase-A early exaggeration factor |
| `init` | `"pca"` | Initialization (`"pca"` mass-weighted classical MDS, or `"random"`) |
| `init_radius` | 1.0 | Target initial layout RMS radius |
| `use_geodesic` | True | Automatic developability-gated geodesic unrolling (2D only) |
| `n_macro` | None | Macro patch count (default `min(384, max(48, round(1.5 * sqrt(N))))`) |
| `atlas_size` | 200,000 | Streaming landmark-atlas threshold |
| `n_ivf` / `n_probe` | 1,024 / 32 | IVF partitions and probes (atlas & CPU approximate k-NN) |
| `alpha_seed` | 0.5 | Density-tempering exponent for landmark/atlas seeding |
| `grid_size` | None | Particle-mesh FFT grid (default 1024 CUDA; 256/512 CPU) |
| `core` | False | Cauchy core repulsion mode |
| `compression` | 0.0 | Opt-in radial compression coupling (uses legacy 64-anchor path) |
| `device` / `seed` | `"auto"` / 42 | Execution device and deterministic RNG seed |

</details>

---

## Direct-Path Benchmark: 0.16.1 vs 0.17.0 (NVIDIA H100, 5 Interleaved Repeats)

Measured with default `MERIDIAN(device="cuda", seed=rep)` in one session via persistent pipe workers running strictly interleaved repeats against live 0.16.1 (`e7c67e5f`; 1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.16.1 (s) | Time 0.17.0 (s) | VRAM 0.16.1 (MiB) | VRAM 0.17.0 (MiB) | Recall@15 0.16.1 | Recall@15 0.17.0 | Purity@15 0.16.1 | Purity@15 0.17.0 | Global Sp 0.16.1 | Global Sp 0.17.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 0.941 (IQR 0.059) | 0.872 (IQR 0.071) | 903 | 904 | 0.3879 | 0.3876 | 0.9538 | 0.9538 | 0.6533 | 0.6489 |
| Fashion-MNIST 70K | 0.909 (IQR 0.028) | 0.925 (IQR 0.067) | 906 | 907 | 0.3988 | 0.3985 | 0.7856 | 0.7869 | 0.8862 | 0.8854 |
| Heart 60K | 0.841 (IQR 0.026) | 0.851 (IQR 0.027) | 852 | 853 | 0.3431 | 0.3435 | 0.7258 | 0.7256 | 0.7984 | 0.7967 |
| Immune 33K | 0.947 (IQR 0.101) | 1.020 (IQR 0.152) | 638 | 638 | 0.2846 | 0.2850 | 0.9402 | 0.9404 | 0.9509 | 0.9506 |
| Hierarchical Tree 30K | 0.637 (IQR 0.034) | 0.682 (IQR 0.026) | 505 | 506 | 0.1658 | 0.1645 | 1.0000 | 1.0000 | 0.9763 | 0.9758 |
| Hydra 22K | 0.654 (IQR 0.138) | 0.668 (IQR 0.019) | 418 | 418 | 0.4083 | 0.4089 | 0.8733 | 0.8732 | 0.9274 | 0.9265 |
| Mammoth | 0.280 (IQR 0.045) | 0.280 (IQR 0.015) | 233 | 233 | 0.8086 | 0.8081 | 0.9626 | 0.9628 | 0.9816 | 0.9816 |
| Swiss Roll 15K | 0.455 (IQR 0.028) | 0.470 (IQR 0.031) | 354 | 355 | 0.8870 | 0.8872 | 0.9586 | 0.9586 | 0.3863 | 0.3863 |

All 8 direct-path datasets (N ≤ 70,000) stay at matched VRAM; wall time is faster on MNIST (0.941 → 0.872 s), unchanged within spread on Swiss Roll (0.455 → 0.470 s, spread 0.090 s), and slightly slower on Hierarchical Tree (0.637 → 0.682 s); Recall@15 and Purity@15 stay within 0.0013 while MNIST Global Sp shifts −0.0044 (0.6533 to 0.6489).

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in both 0.16.1 and 0.17.0 (0 false triggers on controls).

---

## Independent 21-Dataset Open Benchmark (0.16.1 vs. 0.17.0)

Evaluated on 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator 5-repeat means:** `mean_recall15` 0.6091 → 0.6091 (matched), `mean_trust15` 0.9793 → 0.9794, `mean_cont15` 0.9738 → 0.9740, `mean_global_spearman` 0.7912 → 0.7905, `mean_unroll` 0.9947 → 0.9948, misses vs. openTSNE 2 → 2.
- **20 non-1.3M sets (5-repeat means):** Recall@15 +0.0000, Trust@15 +0.0001, Cont@15 +0.0002, Global Sp −0.0007, Purity@15 −0.0000, Centroid Sp +0.0091 (+0.0008 without concentric rings; per-set medians −0.0007, mean driven by one 0.5 rings run in 0.16.1); 0/50 real false unrolls.
- **Evaluator wall time & memory (5 interleaved repeats):** 158.38 → 159.08 s; peak VRAM 1977.8 → 1979.0 MiB; peak RSS 21109.1 → 21107.9 MiB.
- **Curved & 1-D stress suite:** 40/40 curved sheets plus 3/3 narrow strips and 3/3 10:1 tall rolls (46/46); 0/20 rings/trefoil; 0/21 1-D curves up to sigma = 0.35.
- **1.3M mouse brain (5× median, H100, frozen evaluator):** wall 4.359 → 4.412 s, VRAM 1993 → 1993 MiB, R15 0.1302 → 0.1293, T15 0.9511 → 0.9519, C15 0.9360 → 0.9372, Global Sp 0.9148 → 0.9141, p99 45.0 → 44.0, peak bin 531 → 543.
- **13.9M atlas (3 seeds, H100, mean [median]):** wall 36.53 → 36.21 s (36.71 → 36.32 s), VRAM 2189 → 2189 MiB, peak bin 37,916 → 42,926, grid score 0.0091 → 0.0073, alpha_geo = 0.0 (3/3).
- **Depth, shuffle, seed & role-swap nulls:** Depth 0/1 (Jurkat 10×) & 0/3 (Poisson/binary). Shuffle Zeisel 5× 0.98095 → 0.97953, CPU/GPU 0.97890 → 0.98774. Seed 0/5 flips across 10 real sets, PBMC68k R15 SD 0.00070 → 0.00041. Role-swap Jurkat max nov diff 0.313204, ref_drift = 0.0; LOCO AUROC 0.9508.
- **Bounded-joint 50k Gauss nulls (3 seeds, GPU `cap=10k` & CPU `cap=5k`):** GPU 47.5k+2.5k / 2.5k+47.5k / 25k+25k KS 0.0343→0.0353 / 0.1024→0.0329 / 0.0858→0.0347 (out99 10.1%→1.05%, `cd_o` 0.82→1.00); CPU 0.0375→0.0365 / 0.0817→0.0491 / 0.0659→0.0434 (`cd_o` 0.79→0.95).
- **Bounded-joint biology, ENRICH & weighted transport:** 18-seed ENRICH splits 156/180→11/180 by added-batch radius (~5× wider-batch/map radius; mix 0.10→0.60); Mouse rare-10 purity 0.422→0.647 (0/40 lost); SEQ8 R15 0.018→0.042; internal `_fit_reference(sample_weights=...)` 1000×-skew GSp (public `fit()` is unweighted) Denyer 0.824→0.895, Zeisel 0.808→0.899; J→F→J err 0.0779→0.0000.
- **Heart & Placozoan old-cell R15 (5% / 50% / 95%):** Heart 0.296→0.299 / 0.246→0.248 / 0.126→0.314; Placozoan 0.308→0.317 / 0.256→0.261 / 0.159→0.349 (new-cell R15 dips slightly in 3/6 splits: Heart 50% 0.254→0.251, Placozoan 5% 0.102→0.099 & 50% 0.269→0.264).
- **Structureless nulls (5× median, 50k / 200k / 400k):** 50D Gauss KS 0.0476→0.0444 / 0.0439→0.0423 / 0.0310→0.0308; 20D disc KS 0.0178→0.0187 / 0.0301→0.0288 / 0.0267→0.0261.
- **Ladder, skewed null & blobs8 (H100):** 50D ladder KS 0.0477→0.0447 / 0.0370→0.0367 / 0.0283→0.0280 (2M 30D Gauss KS 0.0161→0.0163); 100D `Gamma(0.5)` KS 0.0976→0.0954 / 0.0997→0.0965 / 0.0947→0.0883 (0/9 false unrolls); `blobs8` ≥ 0.45 4/10→4/10 (mean f4 0.420→0.423; CPU s42 0.192→0.590, 40-seed GPU p=0.59 / 20-seed CPU p=0.15).
- **CPU 4-thread & warm-cache incremental timings:** 32-D 8 blobs (3× mean): N = 2k 3.383→3.610 s, 12k 6.600→6.316 s, 30k 15.926→16.381 s. Warm-cache CPU-1T frozen `partial_fit` 1k+300 0.511→0.526 s, 10k+2k 1.598→1.579 s (CUDA 0.406→0.345 s); joint 1.309→1.262 s.

![MERIDIAN 0.17.0 streaming and composition-shift benchmark plate](docs/meridian-v017-streaming.png)
*Bounded-joint streaming on 50k Gaussians (a, b), capped rare-cluster composition shift with all 10 enlarged insets (c, e), real immune cells (d), 5-dataset capped old-cell R15 (f), and GPU update cost (g).*

### Independent Blind Held-Out Evaluation (0.16.0 Completed; No New 0.17.0 Claim)

Evaluated on 28 unseen datasets (18 real including 3 megascale >200k, 10 curved: 6 unrollable and 4 non-unrollable, plus 5 structureless nulls). **0.17.0** makes no new blind held-out accuracy claim; the table below reports the completed **0.16.0** blind held-out evaluation.

On that blind held-out set, **0.16.0** recorded **7 nominal 95% wins and 0 losses** vs. 0.15.1 (real Trust@15 +0.0036 leaving 0 incumbents significantly better, real ARI +0.0130, curved R15 +0.0068, curved DEMaP +0.0020, unrolling 0.9968 [6/6]).

It recorded 0/27 held-out false unrolls, real wall +0.7%, curved wall −0.8%, and VRAM 0.9998×/0.9994×, at the cost of +9.9% null wall time and open-tier real Global Sp (−0.0025) and DEMaP (−0.0042) dips.

| Method | Real R15 (18) | Real T15 (18) | Real C15 (18) | Real GSp (18) | Real DEMaP (18) | Real CSp (16) | Real ARI (16) | Real Sil (16) | Curved R15 (10) | Curved C15 (10) | Curved DEMaP (10) | Unroll (6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.16.0** (blind held-out) | **0.2837** | 0.9547 | 0.9457 | 0.8400 | **0.7772** | 0.7631 | 0.2703 | 0.0306 | **0.7879** | **0.9987** | **0.7865** | **0.9968** (6/6) |
| MERIDIAN 0.15.1 (blind held-out ctrl) | 0.2818 | 0.9511 | 0.9457 | **0.8410** | 0.7765 | **0.7672** | 0.2573 | 0.0252 | 0.7811 | 0.9984 | 0.7845 | 0.9960 (6/6) |
| MERIDIAN 0.15.0 (prior blind) | 0.2820 | 0.9509 | 0.9457 | 0.8408 | 0.7767 | 0.7646 | 0.2639 | 0.0256 | 0.7812 | 0.9985 | 0.7845 | 0.9962 |
| AnchorMap 0.2.0 | 0.2691 | 0.9486 | 0.9439 | 0.8151 | 0.7556 | 0.7470 | 0.2360 | 0.0011 | 0.7304 | 0.9957 | 0.5759 | 0.2460 |
| openTSNE | 0.2785 | **0.9559** | 0.9455 | 0.5106 | 0.5475 | 0.4850 | 0.2243 | -0.0103 | 0.7453 | 0.9944 | 0.5135 | 0.4272 |
| UMAP 0.5.11 | 0.1261 | 0.9454 | 0.9459 | 0.5417 | 0.5893 | 0.5443 | 0.2845 | 0.1033 | 0.6490 | 0.9976 | 0.7024 | 0.8483 |
| PyMDE | 0.1157 | 0.9408 | **0.9504** | 0.5543 | 0.6263 | 0.4882 | 0.2889 | **0.1205** | 0.6167 | 0.9965 | 0.5791 | 0.4795 |
| PaCMAP | 0.1068 | 0.9370 | 0.9373 | 0.5779 | 0.6230 | 0.6096 | 0.2821 | 0.0956 | 0.6112 | 0.9971 | 0.5886 | 0.3272 |
| TriMAP | 0.1077 | 0.9326 | 0.9382 | 0.6171 | 0.6111 | 0.5961 | 0.2933 | 0.0579 | 0.5623 | 0.9977 | 0.5706 | 0.2808 |
| PHATE | 0.0857 | 0.8903 | 0.9305 | 0.6217 | 0.6234 | 0.5804 | **0.3237** | 0.0286 | 0.4539 | 0.9930 | 0.6235 | 0.8064 |
| PCA | 0.0240 | 0.8200 | 0.9145 | 0.7256 | 0.6607 | 0.6180 | 0.2151 | -0.0711 | 0.3465 | 0.9964 | 0.5602 | 0.2493 |
| MERIDIAN 0.13.0 (prior blind) | 0.2816 | 0.9507 | 0.9459 | 0.8408 | 0.7767 | 0.7643 | 0.2634 | 0.0235 | 0.7798 | 0.9984 | 0.7844 | 0.9965 |
| MERIDIAN 0.12.0 (prior blind) | 0.2801 | 0.9512 | 0.9458 | 0.8385 | 0.7737 | 0.7598 | 0.2668 | 0.0265 | 0.7812 | 0.9982 | 0.7791 | 0.9922 |

On real datasets, **0.16.0** is strictly #1 (95% significant over all 8 incumbents) on Recall@15, Global Sp, and DEMaP, and closes Trust@15 to 0.9547 (within 0.0012 of openTSNE's 0.9559, 0 incumbents significantly better), while trailing PyMDE on Cont@15 (0.9457 vs. 0.9504) and Silhouette (0.0306 vs. 0.1205) and PHATE on K-means ARI (0.2703 vs. 0.3237).

On curved datasets, **0.16.0** is strictly #1 over all 8 incumbents on Recall@15 (0.7879) and Cont@15 (0.9987), #1 by mean on DEMaP (0.7865) and unrolling (0.9968, 6/6 ≥ 0.90), and #2 on Trust@15 (0.9990 vs. openTSNE 0.9992, 0 incumbents significantly better).

On curved Global Sp, 0.16.0 ranks #6 of 9 (0.6618; AnchorMap, PaCMAP, TriMAP, and PCA are significantly higher). Earlier Generation 1 held-out tests showed 0.12.0 cut mean GPU VRAM by 51.3% vs. 0.10.1 (837.1 to 407.3 MiB) at parity.

---

## 71-Dataset Benchmark — 0.16.1 vs 0.17.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.16.1, MERIDIAN 0.17.0, and AnchorMap 0.2.0 ran interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; two warmup fits per worker) on one NVIDIA H100 (80 GB HBM3).

Centroid Spearman averages over the 55 non-null datasets in AnchorMap's published 15-method pool. Published competitor rows (`pub.`) report ranks from AnchorMap's published 15-method pool; `H100` rows report same-machine reruns. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.17.0 (seed 0)** | **3.5732** (#1) | 3.6620 | 3.4548 | 0.4859 | 0.4795 | **0.4814** | **0.9604** | **0.9624** | 0.7639 | **0.7393** | 0.8547 | 0.3454 | **0.1356** | 0.285 / 0.447 |
| MERIDIAN 0.17.0 (3-seed) | 3.5913 ± 0.0200 | 3.7066 | 3.4377 | 0.4857 | 0.4792 | 0.4811 | 0.9604 | 0.9623 | 0.7635 | 0.7384 | 0.8566 | 0.3459 | 0.1346 | 0.301 / 0.445 |
| MERIDIAN 0.16.1 (seed 0) | 3.5926 (#1) | 3.7218 | **3.4204** | **0.4861** | **0.4797** | **0.4814** | 0.9602 | 0.9621 | 0.7645 | 0.7387 | **0.8572** | 0.3472 | 0.1341 | 0.304 / 0.441 |
| MERIDIAN 0.16.1 (3-seed) | 3.6074 ± 0.0297 | 3.7218 | 3.4547 | 0.4859 | 0.4794 | 0.4811 | 0.9605 | 0.9622 | 0.7643 | 0.7378 | 0.8536 | 0.3450 | 0.1325 | 0.304 / 0.438 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4830 | 0.4769 | 0.4736 | 0.9575 | 0.9607 | **0.7699** | 0.7215 | 0.8473 | **0.3487** | 0.1280 | **0.281** / **0.311** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4828 | 0.4767 | 0.4735 | 0.9574 | 0.9608 | 0.7706 | 0.7216 | 0.8420 | 0.3450 | 0.1278 | 0.279 / 0.309 |
| AnchorMap 0.2.0 (pub., s0) | 4.3078 (#2) | 4.4225 | 4.1547 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3464 (#3) | 6.2236 | 4.1768 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8191 (#4) | 4.9613 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3809 (#5) | **3.5282 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4982 | 9.0047 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.17.0 moves 71-dataset 3-seed Overall Rank 3.6074 → 3.5913 (within ±0.02–0.03 seed spread; Local 3.7218 → 3.7066, Global 3.4547 → 3.4377; seed-0 3.5732 vs. AnchorMap's 4.3078), improving continuity (54/71) and silhouette (52/66) while Global Sp dips −0.0008 across 56/71 sets and t-SNE leads Local Rank (3.5282).

Mean GPU wall time is 0.445 s vs. 0.438 s in 0.16.1 (median 0.301 vs. 0.304 s), with mean VRAM 0.433 GB (vs. 0.433 GB in 0.16.1 and 0.438 GB for AnchorMap; max VRAM 2.325 GB vs. AnchorMap's 1.247 GB).

**Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.17.0 DEMaP 0.9973 and LCMC@10 0.8696 in 0.523 s (0.16.1: 0.9972 / 0.8692 in 0.500 s; AnchorMap 0.2.0: 0.3884 / 0.7868 in 0.345 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.17.0).*

---

## Honest Trade-Offs and Limitations

- **Real capped streaming trade-offs:** `immune_33k` rand-10% mix shifts 0.689→0.673 and 50-50 mix 0.804→0.737 (splits 1→0, old/new R15 up), `rare_donor` splits 20→23 (new R15 0.210→0.223), and `PBMC_68k` mix 0.795→0.751 (splits cut 2/66→1/66).
- **Case-B & frozen 10k+2k trade-offs:** Case-B share err drops 42× (0.3185→0.0075, purity 0.9999, maj R15 0.046→0.091), while KMeans ARI shifts mean 1.000→0.624 / med 1.000→0.531 (consistent with non-streaming MERIDIAN ARI 0.4618). Frozen 10k+2k Global Sp shifts 0.7354→0.7444 (CPU) / 0.7225→0.7215 (CUDA).
- **Bounded-joint update wall & 3-D halo:** Scaling relaxation steps (160→700; 673 at 95% new) drives 42–56% of added GPU time on heavy updates (2.5k+47.5k 0.27→0.56 s, Heart 95% 0.15→0.25 s) and 85% on CPU (3.40→8.47 s), while the bilateral warp drives 47.5k+2.5k GPU (0.20→0.27 s, ~6% from steps); 3-D 50k Gauss has 1.8%–3.1% past the 99% rim.
- **First-crossing old-cell shift:** Re-projecting cached old cells on first-crossing 95%-new updates moves old cells ~2× further after alignment (mean shift as share of map radius: Heart 0.133→0.287 across 3/3 seeds, Placozoan 0.160→0.267).
- **Wide-feature GPU VRAM & `digits` joint update:** Wide joint updates (50k+400k × 1,000 features) use more peak VRAM (2.91→4.57 GiB [2,981→4,685 MiB], wall 43→78 s), while narrow megascale updates (50 features, 100k+3M) use less (3.07→2.12 GiB [3,143→2,171 MiB]). Joint `partial_fit` on `digits` (75/25 CPU) shifts Global Sp 0.6420→0.6373 and R15 0.5890→0.5878.
- **Sparse surviving anchors, Global Sp & null `maha`:** When a moved rare cluster keeps only 1–2 surviving anchors, Bessel-corrected gating can leave cells partway between old and new positions. 71-dataset Global Sp dips −0.0008 (MNIST −0.0044); Gauss `maha` shifts toward ideal 1.0 (0.757→0.815 at 50k, 0.871→0.886 at 2M, all < 1.0, 0 false calls).
- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **Verification & determinism:** Full CUDA+CPU pytest passes 272/272 (0 failures) and clean Py3.12 CPU-4T CI passes 221/221 (45 skipped, 0 failures). Repeatability `dd`, `:98` (sparse-dense), `:58` (scale invariance), and `v090` CUDA-graph parity all pass 10/10 on CUDA (min 0.999976 / 0.999986 / 0.999951 / 0.9800).
- **CPU Numba cache caveat:** Exact CPU bit-identity across repeated runs requires a warm Numba cache (see `docs/design-constants.md`).
- **Heavily noisy Swiss roll (`noise1.0`) & novel connected queries:** `noise1.0` stays un-unrolled (alpha = 0.0) due to point-local thickness. Use `transform_with_diagnostics()` or `partial_fit(freeze_reference=True)` for novel populations.

## Quick Start

```bash
# CPU or PyTorch fallback
pip install meridian-embed

# Recommended on NVIDIA GPUs (enables native CUDA kernels & full speed/VRAM scaling)
pip install "meridian-embed[cuda]"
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

For unscaled scRNA-seq PCA (`log1p -> HVG -> PCA50`), passing `metric="cosine"` normalizes radial gene-count norm differences and yields clean, well-filled cluster layouts at zero extra cost.

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

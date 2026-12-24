# MERIDIAN (meridian-embed 0.17.1)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants; fixed dimensionless constants and sweeps are listed in [`docs/design-constants.md`](docs/design-constants.md).

> Above `atlas_size` (default 200,000), it switches to streaming landmark-atlas projection with frozen Sinkhorn balancing and all-row 512-point chart refinement.

> Both `fit()` and joint `partial_fit(freeze_reference=False)` share the whole-patch population objective; only `metric="precomputed"` and opt-in `compression > 0` use the legacy 64-anchor path. Geodesic unrolling runs for `n_components == 2` only (with selective parent splitting when `alpha_geo > 0`), and CPU fits use IVF k-NN when `len(centroids) > n_probe`.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (see the 0.17.1 tables below for current timings, VRAM, and accuracy). Panel D grey line is a pre-release build before anchoring the CUDA-graph pool, not 0.8.0.*

---

## Highlights in 0.17.1

MERIDIAN 0.17.1 ships four zero-constant precision, streaming, and numerical stability upgrades over 0.17.0 (open non-derived constants stay at 2):

- **Single-outlier-proof float32 near-duplicate scale (`ood.py`):** Uses dtype epsilon times the 2nd-largest neighbor distance, slashing 131k coincident/near-duplicate snapping 3.9× (0.150%→0.039%, 0.0 drift, 18.64→15.92 ms) and lifting PBMC 68K transform Trust@15 (0.9056→0.9070) and Cont@15 (0.8987→0.9001).
- **Hub-only Sinkhorn query damping (`ood.py`):** Clamps `f_dual <= 0` at query time to suppress hubs without amplifying sparse outliers, slashing 400k 50-D Gauss KS 1.79× (0.0311→0.0174), 2M 50-D ladder KS 20% (0.0275→0.0221), and 1.3M peak bin (577→398).
- **Restored `base_steps` (160) on capped joint `partial_fit` (`_incremental.py`):** Speeds heavy GPU updates 1.37–1.43× (2.5k+47.5k 0.542→0.380 s) and 3-seed CPU updates 1.52–1.76× (2.5k+47.5k 5.40→3.07 s, 17% lower KS), cuts 95% old-cell shift (medians 1.5× Heart / 2.7× Placozoan; means 2.2× / 2.1×), and trims ENRICH splits 13→5/180 (p = 0.06).
- **Exact analytic `2 f (1 - f)` CIC self-energy (`_cpu.py`, `_opt_cuda.py`, `primitives.py`, `_nd.py`, `_incremental.py`):** Accumulates per-particle self-energy in float64 across CPU and CUDA 2-D/3-D, eliminating negative-Z clamp errors on coarse unequal-weight grids (17-pt G=64 rel err 1.00000→0.00001).
- **Remaining non-derived constants (2, unchanged from 0.17.0):** `meridian.py:369,371,454` (duplicate at `_incremental.py:366`) and `geodesic.py:500`; zero new constants added.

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

## Direct-Path Benchmark: 0.17.0 vs 0.17.1 (NVIDIA H100, 5 Interleaved Repeats)

Measured interleaved on NVIDIA H100 (1 warmup + 5 timed repeats; median and IQR) against live 0.17.0 (`390de0bc`): six datasets ran at `seed=0` in one session, while Mammoth and Swiss Roll 15K ran at `seed=rep` in a paired H100 session matching 0.17.0's definitions.

| Dataset | Time 0.17.0 (s) | Time 0.17.1 (s) | VRAM 0.17.0 (MiB) | VRAM 0.17.1 (MiB) | Recall@15 0.17.0 | Recall@15 0.17.1 | Purity@15 0.17.0 | Purity@15 0.17.1 | Global Sp 0.17.0 | Global Sp 0.17.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 1.238 (IQR 0.017) | 1.126 (IQR 0.109) | 903 | 904 | 0.3862 | 0.3866 | 0.9527 | 0.9528 | 0.6470 | 0.6476 |
| Fashion-MNIST 70K | 1.198 (IQR 0.015) | 1.211 (IQR 0.052) | 907 | 907 | 0.3984 | 0.3989 | 0.7869 | 0.7874 | 0.8861 | 0.8860 |
| Heart 60K | 1.163 (IQR 0.018) | 1.163 (IQR 0.065) | 853 | 853 | 0.3435 | 0.3436 | 0.7240 | 0.7248 | 0.7965 | 0.7966 |
| Immune 33K | 1.279 (IQR 0.044) | 1.257 (IQR 0.014) | 639 | 639 | 0.2846 | 0.2841 | 0.9392 | 0.9392 | 0.9512 | 0.9512 |
| Hierarchical Tree 30K | 1.006 (IQR 0.008) | 1.006 (IQR 0.016) | 507 | 507 | 0.1656 | 0.1664 | 1.0000 | 1.0000 | 0.9770 | 0.9771 |
| Hydra 22K | 1.059 (IQR 0.021) | 1.024 (IQR 0.008) | 443 | 442 | 0.4084 | 0.4077 | 0.8732 | 0.8728 | 0.9258 | 0.9257 |
| Mammoth | 0.538 (IQR 0.083) | 0.550 (IQR 0.026) | 246 | 246 | 0.8085 | 0.8072 | 0.9629 | 0.9627 | 0.9816 | 0.9815 |
| Swiss Roll 15K | 0.658 (IQR 0.071) | 0.665 (IQR 0.013) | 383 | 383 | 0.8870 | 0.8868 | 0.9586 | 0.9586 | 0.3863 | 0.3863 |

All 8 direct-path datasets (N ≤ 70,000) stay at identical VRAM and matched speed; Heart Purity@15 improves (0.7240→0.7248) while Immune Recall@15 shifts −0.0005 and Hydra Purity@15 shifts −0.0004.

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in both 0.17.0 and 0.17.1 (0 false triggers on controls).

---
## Independent 21-Dataset Open Benchmark (0.17.0 vs. 0.17.1)

Evaluated on 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator 5-repeat means:** `mean_recall15` 0.6093 → 0.6091, `mean_trust15` 0.9794 → 0.9795, `mean_cont15` 0.9740 → 0.9740, `mean_global_spearman` 0.7904 → 0.7906, `mean_unroll` 0.9947 → 0.9948, misses vs. openTSNE 2 → 2.
- **20 non-1.3M sets (5-repeat means):** Recall@15 -0.0002, Trust@15 -0.0000, Cont@15 -0.0000, Global Sp +0.0002, Purity@15 +0.0000, Centroid Sp +0.0018; 0/50 real false unrolls.
- **Evaluator wall time & memory (5 interleaved repeats):** 156.31 → 155.12 s; peak VRAM 1979.6 → 1979.6 MiB; peak RSS 26226.3 → 26221.9 MiB.
- **Curved & 1-D stress suite:** 40→40/40 curved sheets plus 6/6 narrow/aniso rolls; 0/20 rings/trefoil; 0/21 1-D curves up to sigma = 0.35; mixed roll+cloud roll_sp 0.9857→0.9861.
- **1.3M mouse brain (5× median, H100, frozen evaluator):** wall 4.825 → 4.953 s, VRAM 2219 → 2219 MiB, R15 0.1284 → 0.1310, T15 0.9522 → 0.9527, C15 0.9371 → 0.9370, Global Sp 0.9143 → 0.9148, p99 42.0 → 44.0, peak bin 577 → 398.
- **13.9M atlas (3 seeds, H100, mean):** wall 38.45 → 39.13 s, VRAM 2397 → 2397 MiB, peak bin 66,313 → 62,473, grid score 0.0126 → 0.0141, alpha_geo = 0.0 (3/3).
- **Depth, shuffle, seed & role-swap nulls:** Depth 0/1 (Jurkat 10×) & 0/3 (Poisson/binary). Shuffle Zeisel 5× 0.97065 → 0.97077, CPU/GPU 0.98939 → 0.98951. Seed 0/5 flips across 10 real sets, PBMC68k R15 SD 0.00074 → 0.00066. Role-swap Jurkat max nov diff 0.25797, ref_drift = 0.0; LOCO AUROC 0.9508.
- **Bounded-joint 50k Gauss GPU (`cap=10k`, 3 seeds):** 47.5k+2.5k / 2.5k+47.5k / 25k+25k wall 0.264→0.255 / 0.542→0.380 / 0.358→0.261 s; KS 0.0345→0.0339 / 0.0336→0.0336 / 0.0338→0.0369 (all within spread).
- **Bounded-joint 50k Gauss CPU (`cap=5k`, 3 seeds):** wall 2.29→2.17 / 5.40→3.07 / 3.53→2.33 s; KS 0.0342→0.0213 / 0.0526→0.0435 / 0.0459→0.0354.
- **Bounded-joint biology, ENRICH & weighted transport:** 18-seed ENRICH splits 13/180→5/180 (p = 0.06; 0.17.0 shipped 11/180; mix 0.612→0.620); Mouse rare-10 purity 0.652→0.668 (0/40 lost); 95% old-cell shift medians 0.269→0.176 (1.5× Heart) / 0.465→0.170 (2.7× Placozoan; means 0.391→0.177 / 0.464→0.221); 1000×-skew internal GSp Denyer 0.896→0.896, Zeisel 0.899→0.899; J→F→J err 0.0000.
- **Structureless nulls (5× median, 50k / 200k / 400k):** 50D Gauss KS 0.0442→0.0438 / 0.0429→0.0424 / 0.0311→0.0174; 20D disc KS 0.0161→0.0172 / 0.0293→0.0297 / 0.0250→0.0253.
- **Ladder, skewed null & blobs8 (H100):** 50D ladder KS 0.0440→0.0441 / 0.0366→0.0299 / 0.0275→0.0221 (2M 30D Gauss KS 0.0161→0.0350, peak bin 16.7→13.0); 100D `Gamma(0.5)` KS 0.0934→0.0930 / 0.0972→0.0982 / 0.0871→0.0887 (0/9 false unrolls); `blobs8` ≥ 0.45 3/10→5/10 (20-seed Mann–Whitney p = 0.3104 at a1500 [6→8/20], p = 0.3235 at a3000 [8→5/20]).
- **CPU 4-thread & warm-cache incremental timings:** 32-D 8 blobs (3× mean): N = 2k 3.369→3.426 s, 12k 10.807→10.728 s, 30k 23.638→24.292 s. Warm-cache CPU-1T frozen `partial_fit` 1k+300 0.740→0.755 s, 10k+2k 2.115→2.142 s (CUDA 0.309→0.311 s); joint 1.353→1.344 s.

![MERIDIAN 0.17.0 streaming and composition-shift benchmark plate](docs/meridian-v017-streaming.png)
*Bounded-joint streaming plate rendered on MERIDIAN 0.17.0 vs. 0.16.1 (unchanged; 0.17.0 shipped 11/180 ENRICH splits). In 0.17.1, ENRICH splits drop 13/180→5/180 (p = 0.06) and heavy GPU updates run 1.37–1.43× faster, while panel-b GPU trade-offs widen (radius error 0.053→0.108, rim tail 1.0%→1.5%, new center-density error 0.054→0.155).*

### Independent Blind Held-Out Evaluation (0.16.0 Completed; No New 0.17.1 Claim)

Evaluated on 28 unseen datasets (18 real including 3 megascale >200k, 10 curved: 6 unrollable and 4 non-unrollable, plus 5 structureless nulls). **0.17.1** makes no new blind held-out accuracy claim; the table below reports the completed **0.16.0** blind held-out evaluation.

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

## 71-Dataset Benchmark — 0.17.0 vs 0.17.1 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.17.0 and MERIDIAN 0.17.1 ran interleaved across 3 seeds (0, 1, 2; 426 fits, 0 errors; two warmup fits per worker) on one NVIDIA H100 (80 GB HBM3), scored against AnchorMap's published 15-method pool.

Centroid Spearman averages over the 55 non-null datasets in AnchorMap's published 15-method pool. Published competitor rows (`pub.`) report ranks from AnchorMap's published 15-method pool; `H100` AnchorMap rows carry forward from the same-machine 0.17.0 run. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.17.1 (seed 0)** | 3.5610 (#1) | 3.6655 | 3.4218 | 0.4858 | 0.4794 | 0.4813 | **0.9604** | **0.9624** | 0.7633 | 0.7388 | 0.8579 | **0.3494** | **0.1377** | 0.293 / 0.414 |
| MERIDIAN 0.17.1 (3-seed) | 3.5939 ± 0.0316 | 3.6948 | 3.4594 | 0.4858 | 0.4793 | 0.4811 | 0.9605 | 0.9623 | 0.7631 | 0.7380 | 0.8543 | 0.3471 | 0.1353 | 0.302 / 0.409 |
| MERIDIAN 0.17.0 (seed 0) | **3.5478** (#1) | 3.6585 | **3.4003** | **0.4859** | **0.4794** | **0.4814** | 0.9603 | **0.9624** | 0.7634 | **0.7390** | **0.8598** | 0.3480 | 0.1367 | **0.275** / 0.435 |
| MERIDIAN 0.17.0 (3-seed) | 3.5893 ± 0.0376 | 3.6995 | 3.4424 | 0.4857 | 0.4793 | 0.4811 | 0.9606 | 0.9623 | 0.7633 | 0.7382 | 0.8569 | 0.3466 | 0.1351 | 0.282 / 0.416 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4830 | 0.4769 | 0.4736 | 0.9575 | 0.9607 | **0.7699** | 0.7215 | 0.8473 | 0.3487 | 0.1280 | 0.281 / **0.311** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4828 | 0.4767 | 0.4735 | 0.9574 | 0.9608 | 0.7706 | 0.7216 | 0.8420 | 0.3450 | 0.1278 | 0.279 / 0.309 |
| AnchorMap 0.2.0 (pub., s0) | 4.3031 (#2) | 4.4225 | 4.1440 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3464 (#3) | 6.2236 | 4.1768 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8191 (#4) | 4.9613 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3809 (#5) | **3.5282 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4982 | 9.0047 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.17.1 holds #1 Overall Rank (3.5939 ± 0.0316 vs. 0.17.0 3.5893 ± 0.0376, AnchorMap 4.3031), nudging 3-seed Local Rank (3.6995→3.6948), ARI, and Silhouette slightly up while every individual accuracy metric stays within seed spread.

Mean GPU wall time is 0.409 s vs. 0.416 s in 0.17.0 (median 0.302 vs. 0.282 s), with identical mean VRAM 0.433 GB (max VRAM 2.325 GB).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.17.1).*

---

## Honest Trade-Offs and Limitations

- **Hub-only Sinkhorn (30-D 2M & GPU 50k):** Clamping `f_dual <= 0` cuts 50-D 400k/2M KS (0.0311→0.0174 / 0.0275→0.0221) and 30-D 2M peak bin (16.7→13.0), while 30-D 2M KS shifts 0.0161→0.0350 (<0.05). On GPU 50k updates, `radius_ratio_err` (0.016–0.055→0.067–0.138), `cd_o_err`/`cd_n_err`, and `new_out99` (1.0%→1.5% on 47.5k+2.5k) widen.
- **3-seed CPU 50k balance:** Heavy CPU updates run 1.52–1.76× faster with 17–23% lower KS (47.5k+2.5k is 1.06× faster, 38% lower KS), while 47.5k+2.5k `cd_n_err` (0.0263→0.0903) / `cd_o_err` (0.0636→0.1188) and 25k+25k `radius_ratio_err` (0.0165→0.0474) / `new_own_batch_excess` (0.0300→0.0344) widen.
- **Real capped streaming & Case-B:** Restoring `base_steps = 160` cuts 95% old-cell shift (medians 1.5×/2.7×), while `immune_33k` sorted/rand10 mix dips 0.705→0.691 / 0.677→0.665, `PBMC_68k` mix dips 0.748→0.736, Case-B mean ARI dips 0.624→0.533 (medians flat 0.530→0.529), and Placozoan 95% new R15 dips 0.332→0.325.
- **Frozen 10k+2k & megascale wall:** CUDA frozen 10k+2k shifts 0.324→0.310 R15 / 0.740→0.720 GSp (CPU rises 0.288→0.297 / 0.720→0.728), 13.9M atlas wall ticks 38.45→39.13 s (+1.8%), CPU-1T `blobs10` wall ticks 0.881→0.971 s, and `blobs8` ≥ 0.45 is 3/10→5/10 on 10 seeds (20-seed Mann–Whitney p = 0.3104 / 0.3235).
- **Checkpoints & multi-outlier edge cases:** Saved 0.17.0 atlas checkpoints loaded in 0.17.1 shift query coordinates slightly due to hub-only clamping. New regression on extreme geometry vs. 0.17.0: with >= 2 far neighbors (>100,000 widths away) around an ultra-tight (<1/2,900) cluster, queries can land 137–370 cluster widths away where 0.17.0 stayed within 1.
- **Sparse surviving anchors & wide-feature updates:** When a moved rare cluster keeps only 1–2 surviving anchors, Bessel-corrected gating can leave cells partway between old and new positions. Wide joint updates (50k+400k × 1,000 features) use more peak VRAM (2.91→4.57 GiB), whereas narrow megascale updates (100k+3M × 50) use less (3.07→2.12 GiB) (measured 0.16.1→0.17.0; not re-measured in 0.17.1).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **Verification & determinism:** Full CUDA+CPU pytest passes 276/276 (0 failures) and clean Py3.12 CPU-4T CI passes 225/225 (45 skipped, 0 failures). Repeatability `dd`, `ds` (sparse-dense), `l58` (scale invariance), and `v090` CUDA-graph parity all pass 10/10 on CUDA (min 0.999963 / 0.999976 / 0.999950 / 0.983659).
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

# MERIDIAN (meridian-embed 0.18.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants; the 7 open non-derived constants and sensitivity sweeps are listed in [`docs/design-constants.md`](docs/design-constants.md).

> Above `atlas_size` rows (default 200,000), a 2D CUDA fit now optimizes every row directly whenever free GPU memory allows (fitting up to ~14.3M × 50 rows inside 24 GB VRAM), falling back cleanly with a warning to `atlas_size` landmarks on tight VRAM or CPU. `fit_route_` reports which route ran and why.

> Both `fit()` and joint `partial_fit(freeze_reference=False)` share the whole-patch population objective; only `metric="precomputed"` and opt-in `compression > 0` use the legacy 64-anchor path. Geodesic unrolling runs for `n_components == 2` only (with selective parent splitting when `alpha_geo > 0`), and CPU fits use IVF k-NN when `len(centroids) > n_probe`.

![MERIDIAN 0.18.0 full-row CUDA megascale comparison](docs/meridian-v018-real-maps.png)
*Full-row CUDA megascale maps (bottom) vs. MERIDIAN 0.17.0 200,000 landmarks (top) on 1.3M mouse brain, 1.26M human immune, 585k human lung, and 14.3M 50-D 607-species atlases (50-D recall 0.152→0.305; the H100 table below benchmarks 0.17.1 vs. 0.18.0 on the 307-D 607-species atlas, recall 0.1310→0.2643). Rendered on the same full-row CUDA objective shipped in 0.18.0 (0.18.0 adds hardening guards and hard Voronoi patch centers).*

---

## Highlights in 0.18.0

MERIDIAN 0.18.0 promotes full-row CUDA megascale optimization to the default 2D route above `atlas_size`, paired with four precision, stability, and streaming upgrades (open non-derived constants move from 2 to 7 as the 5 new megascale-engine constants are tracked in `docs/design-constants.md`):

- **Default full-row CUDA megascale engine (`_allrows.py`, `_graph_cuda.py`, `_repulsion_cuda.py`, `_targets_cuda.py`, `_far_links.py`, `_scales.py`, `_moves.py`):** Optimizes every row above `atlas_size` with per-patch potential normalization, multi-scale targets, cost-based far-row splitting (1,500 far outliers on 1M rows in 12.44 s on H100), and automatic landmark fallback.
- **14.27M & 1.3M megascale wins (H100):** 14.27M × 307 (3 seeds) Recall@15 jumps 0.1310→0.2643 (2.02×, Trust@3k 0.8637→0.9164, rim strays 326→1); 1.3M mouse brain (5 seeds) Recall@15 rises 0.1298→0.2126 (+64%, Global Sp 0.9148→0.9259), driving all 5 Open-21 primary metrics up.
- **1.26M immune, 585k lung & 48 sheets (H100, 2 seeds each):** 1.26M immune Recall@15 jumps 0.0573→0.1230 (2.15×, 7.0× fewer NK cuts); 585k lung Recall@15 rises +26% with 3.6× fewer torn links and 36% less VRAM; 48 flat sheets jump 18.5→48/48 (`mean R²` 0.9992).
- **Hard Voronoi patch centers (`meridian.py`, `_incremental.py`):** Removes soft barycentric patch-center blending, lifting Global Sp across the 20 non-1.3M Open-21 sets (+0.0004, with Trust@15 −0.0002 and Cont@15 −0.0004), trimming direct-path VRAM 5.3–7.5%, and lifting 71-dataset Global Sp (0.7634→0.7647) while cutting mean wall time 5.3% and VRAM 12.8%.
- **Multi-outlier median OOD scale (`ood.py`, zero new constants):** Uses median neighbor squared distance, cutting 6-outlier extreme error 8.45→0.79 cluster widths (10.6×) and 131k snapping to 0.000% (0.0 coincident drift).
- **Shrink-only streaming scale alignment (`_incremental.py`):** Aligns full-row fits handed into capped joint `partial_fit` (lifting PBMC 68K capped mix 0.732→0.781 and hitting 1.000 rare-9th purity across all 36 runs; 18-seed ENRICH splits 4→1/180, Fisher p = 0.37, mix 0.592→0.586).
- **Exact parallel Numba CPU Cauchy repulsion on frozen `partial_fit` (closes #20):** Removes the 256-grid cap in `_FrozenRefField2D.repulsion_on_new()`, speeding 4-core CPU 10k+2k shifted subgroup 26–30% (30% in our 5-seed run) (2.611→1.832 s, 5 seeds; larger batches of 3,000/4,096/8,000 added cells take +4%/+20%/+38%).

![MERIDIAN 0.18.0 continuous-group preservation across gaps](docs/meridian-v018-the-cut.png)
*Continuous groups stay intact under per-patch potential normalization on 1.26M human immune cells (top) and a synthetic long population beside a large group (bottom). Rendered on the same full-row CUDA objective as 0.18.0.*

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Historical MERIDIAN 0.9.0 vs 0.8.0 summary plate (see the 0.18.0 tables below for current H100 timings, VRAM, and accuracy). Panel D grey line is a pre-release build before anchoring the CUDA-graph pool, not 0.8.0.*

<details>
<summary>Constructor arguments and fixed defaults (<code>MERIDIAN.__init__</code>)</summary>

All benchmarks use default `MERIDIAN()` with zero per-dataset tuning. Note that `early_exag` and `init_radius` apply to direct and landmark fits and are inactive (without warning) on the default full-row CUDA route (`N > atlas_size`).

| Argument | Default | Role |
|---|---|---|
| `n_components` | 2 | Output embedding dimension (2, 3, or general d) |
| `n_neighbors` | 15 | Local neighborhood scale k |
| `metric` | `"euclidean"` | `"euclidean"`, `"cosine"`, `"correlation"`, or `"precomputed"` |
| `n_epochs` | 700 | Maximum optimization epochs (self-stops at relative velocity < 5e-4) |
| `gamma_macro` | 1.0 | Global multi-scale objective weight |
| `early_exag` | 12.0 | Phase-A early exaggeration factor (direct/landmark route; inactive on full-row CUDA route) |
| `init` | `"pca"` | Initialization (`"pca"` mass-weighted classical MDS, or `"random"`) |
| `init_radius` | 1.0 | Target initial layout RMS radius (direct/landmark route; inactive on full-row CUDA route) |
| `use_geodesic` | True | Automatic developability-gated geodesic unrolling (2D only) |
| `n_macro` | None | Macro patch count (default `min(384, max(48, round(1.5 * sqrt(N))))`) |
| `atlas_size` | 200,000 | Above this many rows: fit every row (CUDA) or this many landmarks; also the size of the reference that `transform()` uses |
| `n_ivf` / `n_probe` | 1,024 / 32 | IVF partitions and probes (atlas & CPU approximate k-NN) |
| `alpha_seed` | 0.5 | Density-tempering exponent for landmark/atlas seeding |
| `grid_size` | None | Particle-mesh FFT grid (default 1024 CUDA; 256/512 CPU) |
| `core` | False | Cauchy core repulsion mode |
| `compression` | 0.0 | Opt-in radial compression coupling (uses legacy 64-anchor path) |
| `device` / `seed` | `"auto"` / 42 | Execution device and deterministic RNG seed |

</details>

---

## Direct-Path Benchmark: 0.17.1 vs 0.18.0 (NVIDIA H100, 5 Interleaved Repeats)

Measured interleaved on NVIDIA H100 (1 warmup + 5 timed repeats; median and IQR) against live 0.17.1 (`16b39dc1`): six datasets ran at `seed=0` and Mammoth / Swiss Roll 15K ran at `seed=rep`.

| Dataset | Time 0.17.1 (s) | Time 0.18.0 (s) | VRAM 0.17.1 (MiB) | VRAM 0.18.0 (MiB) | Recall@15 0.17.1 | Recall@15 0.18.0 | Purity@15 0.17.1 | Purity@15 0.18.0 | Global Sp 0.17.1 | Global Sp 0.18.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 1.023 ± 0.022 | 1.022 ± 0.007 | 903.7 | 835.6 | 0.3862 | 0.3855 | 0.9528 | 0.9530 | 0.6473 | 0.6523 |
| Fashion-MNIST 70K | 1.020 ± 0.009 | 1.020 ± 0.008 | 907.1 | 840.1 | 0.3985 | 0.3989 | 0.7871 | 0.7861 | 0.8858 | 0.8864 |
| Heart 60K | 1.000 ± 0.011 | 0.997 ± 0.018 | 853.4 | 794.2 | 0.3443 | 0.3432 | 0.7247 | 0.7257 | 0.7966 | 0.7987 |
| Immune 33K | 1.070 ± 0.014 | 1.072 ± 0.009 | 638.6 | 604.8 | 0.2840 | 0.2839 | 0.9391 | 0.9400 | 0.9512 | 0.9516 |
| Hierarchical Tree 30K | 0.833 ± 0.004 | 0.837 ± 0.009 | 506.7 | 475.3 | 0.1659 | 0.1665 | 1.0000 | 1.0000 | 0.9775 | 0.9773 |
| Hydra 22K | 0.889 ± 0.007 | 0.894 ± 0.011 | 443.1 | 419.5 | 0.4079 | 0.4074 | 0.8731 | 0.8742 | 0.9259 | 0.9266 |
| Mammoth | 0.498 ± 0.010 | 0.479 ± 0.011 | 245.9 | 245.1 | 0.8065 | 0.8073 | 0.9617 | 0.9632 | 0.9816 | 0.9816 |
| Swiss Roll 15K | 0.593 ± 0.040 | 0.594 ± 0.022 | 385.5 | 383.9 | 0.8867 | 0.8873 | 0.9585 | 0.9587 | 0.3862 | 0.3863 |

Removing soft barycentric patch-center blending trims direct-path VRAM 5.3–7.5% across all datasets N ≥ 22k while lifting Global Sp on MNIST (0.6473→0.6523), Heart (0.7966→0.7987), Fashion-MNIST, Hydra, and Immune, with small ≤ 0.0012 local shifts on Heart, MNIST, and Fashion-MNIST.

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in 0.17.1 and 49/50 in 0.18.0 (0 false triggers on controls).

---

## Megascale Full-Row CUDA Atlases: 0.17.1 vs 0.18.0 (NVIDIA H100)

| Atlas (N × d, seeds) | R15 0.17.1 | R15 0.18.0 | Trust 0.17.1 | Trust 0.18.0 | Global Sp 0.17.1 | Global Sp 0.18.0 | Time 0.17.1 (s) | Time 0.18.0 (s) | VRAM 0.17.1 (GiB) | VRAM 0.18.0 (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14.27M × 307 607-species (3s) | 0.1310 | **0.2643** | 0.8637 | **0.9164** | 0.4576 | **0.4726** | 39.0 | 191.2 | 2.11 | 34.19 |
| 1.3M Mouse Brain (5s) | 0.1298 | **0.2126** | 0.9528 | **0.9626** | 0.9148 | **0.9259** | 4.43 | 9.75 | 1.93 | 2.25 |
| 1.26M Human Immune (2s) | 0.0573 | **0.1230** | 0.9442 | **0.9549** | 0.8944 | **0.9052** | 5.66 | 12.06 | 2.55 | 2.62 |
| 585k Human Lung (2s) | 0.2142 | **0.2707** | 0.9602 | **0.9709** | **0.6708** | 0.6625 | 3.51 | 4.93 | 1.84 | **1.18** |

*Note: 14.27M × 307 uses 307-D input embeddings (34.2 GiB VRAM on H100); at 50 dimensions, 14.3M rows require ~20.3 GiB (`_all_rows_memory` estimates 20.91 GiB) and fit inside a 24 GB GPU.*

---

## Independent 21-Dataset Open Benchmark (0.17.1 vs. 0.18.0)

Evaluated on 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator 5-repeat means (driven by the 1.3M full-row CUDA set):** `mean_recall15` 0.6095→0.6135, `mean_trust15` 0.9796→0.9799, `mean_cont15` 0.9741→0.9743, `mean_global_spearman` 0.7910→0.7921, `mean_unroll` 0.9947→0.9948.
- **20 non-1.3M sets (5-repeat means, hard Voronoi patch-center effect alone):** Recall@15 +0.0000, Trust@15 -0.0002, Cont@15 -0.0003, Global Sp +0.0006, Purity@15 -0.0002, Centroid Sp +0.0077 (-0.0006 excluding concentric-rings seed flip 0.5→1.0); 0/50 real false unrolls.
- **Evaluator wall time & memory (5 interleaved repeats):** 159.72 → 164.44 s; peak VRAM 1979.6 → 2301.1 MiB; peak RSS 26226.1 → 26352.7 MiB.
- **Curved, sheets & 1-D stress suite:** 40→40/40 curved sheets plus 6/6 narrow/aniso rolls; 48 disconnected flat sheets 18.5→48/48 (`mean R²` 0.9992); 0/20 rings/trefoil; 0/21 1-D curves; mixed roll+cloud `roll_sp` 0.9859→0.9859.
- **1.3M mouse brain (5× median, H100, frozen evaluator):** wall 4.428 → 9.753 s, VRAM 1978 → 2301 MiB, R15 0.1298 → 0.2126, T15 0.9528 → 0.9626, C15 0.9371 → 0.9513, Global Sp 0.9148 → 0.9259, peak bin 520 → 93 (5.6× lower crowding).
- **14.27M × 307 607-species atlas (3 seeds, H100, median):** wall 39.05 → 191.20 s, VRAM 2156 → 35009 MiB, R15 0.1310 → 0.2643, T3k 0.8637 → 0.9164, peak bin 71496 → 6709 (10.7×; mean 9.0×), rim strays 326 → 1 (mean 311 → 2.3, 133×).
- **Depth, shuffle, seed & role-swap nulls (5/5 classes, 0 false calls):** Depth 0/1 (Jurkat 10×) & 0/3 (Poisson/binary). Shuffle Zeisel 5× 0.97265→0.97275, CPU/GPU 0.98943→0.97817. Seed 0/5 flips across 10 real sets, PBMC68k R15 SD 0.00073. Role-swap Jurkat med nov diff 0.25797, `ref_drift = 0.0`; LOCO AUROC 0.9508.
- **Bounded-joint 50k Gauss GPU (`cap=10k`, 3 seeds):** 47.5k+2.5k / 2.5k+47.5k / 25k+25k KS 0.0279→0.0360 / 0.0332→0.0344 / 0.0364→0.0318; added points sit closer inside the 99% rim (`new_out99` 1.41%→0.19% on 47.5k+2.5k, 0.80%→0.32% on 25k+25k; distance from ideal 1% grows 0.41→0.81 pp and 0.20→0.68 pp).
- **Bounded-joint 50k Gauss CPU (`cap=5k`, 3 seeds):** wall 2.37→2.39 / 3.16→3.22 / 2.63→2.45 s; KS 0.0213→0.0233 / 0.0435→0.0495 / 0.0354→0.0382.
- **Bounded-joint biology, ENRICH & rare populations:** PBMC 68K capped mix rises 0.732→0.781 (0/66 splits); rare-9th hits 1.000/1.000/1.000 across all 36 runs; 18-seed ENRICH splits 4→1/180 (Fisher p = 0.37, med mix 0.592→0.586); J→F→J drift 0.0000.
- **Imbalanced `imb20k` & 95% old-cell shift:** `imb20k` `a2000`/`a5000` R15 jumps +78%/+57% (0.078→0.139 / 0.088→0.139); 3-seed 95% old-cell shift stays level on Heart (0.180→0.180) and Placozoan (0.217→0.209).
- **Structureless nulls (5× median, 50k–2M):** 0 false unrolls at every size; 20D disc 400k KS drops 34% (0.0264→0.0174); 50D Gauss KS 0.0439→0.0474 / 0.0430→0.0435 / 0.0177→0.0307; 400k Gamma `g64` drops 2.4× (22.99→9.72).
- **2M nulls & `blobs8`:** 50D 2M ladder KS 0.0219→0.0307; 30D 2M Gauss KS 0.0342→0.0542 (0 false unrolls); `blobs8` ≥ 0.45 is 2→4/10 (20-seed Mann–Whitney p = 0.9461 at a1500, p = 0.3369 at a3000).
- **CPU-1T & 4-core incremental timings:** Issue #20 5-seed 4-core CPU 10k+2k shifted subgroup speeds up 26–30% (30% in our 5-seed run) (2.611→1.832 s, R15 0.1727→0.1726); single-thread CPU frozen `partial_fit` 10k+2k exact Cauchy runs 2.023→3.541 s and CUDA runs 0.359→0.375 s.

![MERIDIAN 0.17.0 streaming and composition-shift benchmark plate](docs/meridian-v017-streaming.png)
*Bounded-joint streaming plate rendered on MERIDIAN 0.17.0 vs. 0.16.1 (unchanged; in 0.18.0, PBMC 68K capped mix rises 0.732→0.781, rare-9th hits 1.000/1.000/1.000, and added GPU 50k Gauss points pull slightly inside the 1% rim: 0.19% on 47.5k+2.5k and 0.32% on 25k+25k).*

### Independent Blind Held-Out Evaluation (0.16.0 Completed; No New 0.18.0 Claim)

Evaluated on 28 unseen datasets (18 real including 3 megascale >200k, 10 curved: 6 unrollable and 4 non-unrollable, plus 5 structureless nulls). **0.18.0** makes no new blind held-out accuracy claim; the table below reports the completed **0.16.0** blind held-out evaluation.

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

## 71-Dataset Benchmark — 0.17.1 vs 0.18.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.17.1 and MERIDIAN 0.18.0 ran in clean per-arm subprocesses across 3 seeds (0, 1, 2; 426 fits, 0 errors) on one NVIDIA H100 (80 GB HBM3), scored against AnchorMap's published 15-method pool.

Centroid Spearman averages over the 55 non-null datasets in AnchorMap's published 15-method pool. Published competitor rows (`pub.`) report ranks from AnchorMap's published 15-method pool; `H100` AnchorMap rows carry forward from the same-machine 0.17.0 run.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.18.0 (s0)** | **3.5955 (#1)** | 3.7394 | 3.4036 | 0.4858 | 0.4792 | 0.4812 | 0.9601 | 0.9622 | 0.7656 | 0.7394 | 0.8571 | 0.3480 | 0.1340 | 0.353 / 0.506 |
| **MERIDIAN 0.18.0 (3-seed)** | **3.6080 ± 0.0356 (#1)** | 3.7195 | 3.4594 | 0.4860 | 0.4795 | 0.4812 | 0.9605 | 0.9622 | 0.7647 | 0.7382 | 0.8537 | 0.3447 | 0.1328 | 0.335 / 0.497 |
| MERIDIAN 0.17.1 (s0) | **3.5331 (#1)** | 3.6373 | 3.3942 | 0.4860 | 0.4795 | 0.4815 | 0.9604 | 0.9626 | 0.7638 | 0.7392 | 0.8566 | 0.3533 | 0.1374 | 0.348 / 0.536 |
| MERIDIAN 0.17.1 (3-seed) | **3.5982 ± 0.0567 (#1)** | 3.7066 | 3.4538 | 0.4858 | 0.4793 | 0.4813 | 0.9605 | 0.9624 | 0.7634 | 0.7384 | 0.8544 | 0.3493 | 0.1354 | 0.345 / 0.525 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4830 | 0.4769 | 0.4736 | 0.9575 | 0.9607 | **0.7699** | 0.7215 | 0.8473 | 0.3487 | 0.1280 | 0.281 / **0.311** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4828 | 0.4767 | 0.4735 | 0.9574 | 0.9608 | 0.7706 | 0.7216 | 0.8420 | 0.3450 | 0.1278 | 0.279 / 0.309 |
| AnchorMap 0.2.0 (pub., s0) | 4.3031 (#2) | 4.4225 | 4.1440 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3464 (#3) | 6.2236 | 4.1768 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8191 (#4) | 4.9613 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3809 (#5) | **3.5282 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4982 | 9.0047 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.18.0 holds #1 Overall Rank (3.6080 ± 0.0356 vs. 0.17.1 3.5982 ± 0.0567, AnchorMap 4.3031), lifting Global Sp (0.7634→0.7647), LCMC@10, and kNN@10 while cutting seed-to-seed rank standard deviation 37%.

Mean GPU wall time drops 5.3% (0.525 → 0.497 s; median 0.345 → 0.335 s), mean VRAM drops 12.8% (0.403 → 0.352 GiB; 0.433 → 0.377 GB), and peak single-fit VRAM (CIFAR-10) drops 4.7% (2.325 → 2.216 GB).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.18.0).*

---

## Honest Trade-Offs and Limitations

- **Full-row CUDA wall time & VRAM (1.3M / 1.26M / 585k):** 1.3M brain runs 4.43→9.75 s (1.93→2.25 GiB), 1.26M immune (2s) 5.66→12.06 s (2.55→2.62 GiB), and 585k lung (2s) 3.51→4.93 s (VRAM drops 36% to 1.18 GiB).
- **Full-row CUDA wall time & VRAM (2M / 14.3M):** 2M 50-D ladder runs 5.14→16.12 s (1.94→3.34 GiB), and 14.27M × 307 runs 39.0→191.2 s (2.11→34.19 GiB; 14.3M × 50 uses ~20.3 GiB and fits on 24 GB GPUs; tight VRAM falls back cleanly to landmarks).
- **Full-row CUDA route behaviors (`N > atlas_size`):** `early_exag` and `init_radius` are inactive without warning on this route; map RMS radius jumps with `sqrt(N)` across `atlas_size` (21→403 going from 50,000 to 50,001 rows at `atlas_size=50,000`).
- **Extreme outliers on full-row CUDA:** Extreme far rows shrink the main map (1,000 of 250k rows at 100× compress 99% of rows into 1.4–2.4% of 10,000 canvas cells vs. ~45.5% in 0.17.1) and slow extreme cases (3,000 of 1M rows at 10,000× take 199 s vs. 69 s on L4).
- **Full-row CUDA null flatness:** High-D Gaussians are slightly flatter under full-row CUDA: 30-D 2M KS 0.0342→0.0542 (0 false unrolls across all 5 null classes), 50-D 400k/2M KS 0.0177→0.0307 / 0.0219→0.0307, and 100-D Gamma 400k KS 0.0786→0.0977 (`g64` 2.4× lower).
- **Lung Global Sp, `transform()` & large Swiss rolls:** 585k Lung Global Sp dips 0.6708→0.6625 while Recall@15 rises +26% and torn links drop 3.6×. Because `transform()` still anchors on `atlas_size` rows, 14.3M query recall shifts 0.077→0.067 (~3% training rows > 0.5R). On large synthetic Swiss rolls (N > 200k), 3/6 seeds half-flip (vs. 6/6 frayed in 0.17.1).
- **All-rows → capped joint `partial_fit` (GPU 50k Gauss):** Because added rows undergo barycentric projection shrinkage against un-contracted full-row old cells, `new_out99` pulls inside the ideal 1% rim (0.19% on 47.5k+2.5k, 0.32% on 25k+25k; error from 1% grows 0.41→0.81 pp / 0.20→0.68 pp), and `cd_n_err` (0.054→0.348 / 0.123→0.284) and `radius_ratio_err` widen.
- **Capped streaming & CPU exact Cauchy trade-offs:** Scale alignment adds ~0.07–0.13 s on capped streaming; Case-B `maj_R15` shifts 0.0892→0.0769 and Mouse rare-10 purity shifts 0.6646→0.6390 (0/40 lost). CPU frozen `partial_fit` exact Cauchy (#20) is 26–30% faster on 4 cores at 2,000 added cells, +4%/+20%/+38% slower at 3,000/4,096/8,000 cells, and 1.75× slower on 1 thread (2.02→3.54 s).
- **Open non-derived constants (7):** Two inherited direct-path constants plus 5 newly audited full-row CUDA constants are tracked openly in `docs/design-constants.md` (with fixed `_MAX_FAR = 1024` retired by cost-based far-row splitting).
- **Hard Voronoi patch-center micro-shifts:** Removing soft barycentric patch centers trims direct VRAM 5.3–7.5% and lifts Global Sp (+0.0004 across the 20 non-1.3M sets) while trading small Trust/Cont (−0.0002/−0.0004), 50k Gaussian null KS (0.0439→0.0474, ladder 0.0447→0.0471), Open-20 CSp, and stacking Spearman (0.8698→0.8646).
- **Verification & determinism:** Full L4 CUDA+CPU pytest passes 409/409 (0 failures) and clean Py3.12 CPU-4T `sdist` pytest passes 237/237 (166 CUDA-only skipped, 0 failures). Repeatability `dd`, `ds`, `l58`, and `v090` all pass 10/10 on CUDA (min 0.99999 / 0.99999 / 0.99999 / 0.98539).
- **CPU Numba cache caveat & heavily noisy rolls:** Exact CPU bit-identity across repeated runs requires a warm Numba cache (see `docs/design-constants.md`). Heavily noisy Swiss rolls (`noise1.0`) stay un-unrolled (`alpha = 0.0`) due to point-local thickness.

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

---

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

# MERIDIAN (meridian-embed 0.15.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants; fixed dimensionless constants and sweeps are listed in [`docs/design-constants.md`](docs/design-constants.md).

> Above `atlas_size` (default 200,000), it switches to streaming landmark-atlas projection with frozen Sinkhorn balancing and all-row 512-point chart refinement.

> Both `fit()` and joint `partial_fit(freeze_reference=False)` share the whole-patch population objective; only `metric="precomputed"` and opt-in `compression > 0` use the legacy 64-anchor path. Geodesic unrolling runs for `n_components == 2` only (turn-split patches can exceed 384 when `alpha_geo > 0`), and CPU fits use IVF k-NN when `len(centroids) > n_probe`.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (see the 0.15.0 tables below for current timings, VRAM, and accuracy). Panel D grey line is a pre-release build before anchoring the CUDA-graph pool, not 0.8.0.*

---

## Highlights in 0.15.0

MERIDIAN 0.15.0 replaces the hard `MIN_SHEET_MEDIAN_DEG = 4.0` degree veto with a continuous Euler-Betti and Shannon-entropy 1-D deficit, adds exact `float64` GPU shortest paths and lazy thickness evaluation, unifies joint `partial_fit`, centralizes all 13 chart constants across all 7 backends, and removes unreachable legacy code (−402 net lines in `src/`).

- **Continuous 1-D geodesic deficit (`geodesic.py`):** Replaces the hard integer `MIN_SHEET_MEDIAN_DEG = 4.0` veto with `e_1d = max(e_topo, e_spec)`, combining Euler's first-Betti surface deficit `e_topo` (exact tree short-circuit since `e_bend <= 1.0`) with the 2-hop squared Shannon-entropy deficit `e_spec = (1 - H_2(p))^2`.
- **Unrolling & GPU APSP (`geodesic.py`):** On the selection battery, removes 3/3 false unrolls on noisy 3-D helices (`sigma = 0.15`) while keeping 46/46 curved sheets, 0/20 rings/trefoil, 0/21 1-D curves, and 49/50 on the extended battery. Exact `float64` GPU Bellman-Ford APSP (`128 <= n_c <= 2048`) and lazy patch thickness (`e_topo < e_bend`) limit overhead.
- **Unified joint `partial_fit` (`_incremental.py`):** `partial_fit(freeze_reference=False)` now builds the identical whole-patch `build_population_state` objective as `fit()`, matching full refits on `hier16` and `digits` (leaving only `metric="precomputed"` and `compression > 0` on the legacy 64-anchor path).
- **Deduplication & CPU `float64` fix:** Centralizes all 13 chart constants into `_CHART_CONST` across all 7 CPU/CUDA/PyTorch backends, deduplicates `default_n_macro` and `far_rank_scores`, routes CPU `float64` repulsion through the unified PyTorch FFT path, and retires unreachable legacy internals (−402 net lines in `src/`: +426 / −828).
- **Constant transparency:** Documents all 47 audited constants in `docs/design-constants.md` (28 swept, derived, structural, edge-case, or opt-in; 19 documented without sweeps, 13 medium-severity), adds the constructor table below, and adds the 100-D `Gamma(0.5)` null.
- **Open non-derived / cliff constants (4):** `_incremental.py:618-619`, `meridian.py:342,344,427`, `ood.py:337` (`gamma = 0.5`), and `geodesic.py:446` (`(1 - H_2(p))^2` exponent `2`, replacing the hard degree-4 cliff). `w_glob = 4.8` is also a smooth trade weight documented in `docs/design-constants.md`.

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

## Direct-Path Benchmark: 0.14.0 vs 0.15.0 (NVIDIA H100, 5 Interleaved Repeats)

Measured with default `MERIDIAN(device="cuda", seed=rep)` in one session via persistent pipe workers running strictly interleaved repeats (1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.14.0 (s) | Time 0.15.0 (s) | VRAM 0.14.0 (MiB) | VRAM 0.15.0 (MiB) | Recall@15 0.14.0 | Recall@15 0.15.0 | Purity@15 0.14.0 | Purity@15 0.15.0 | Global Sp 0.14.0 | Global Sp 0.15.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 0.998 (IQR 0.121) | 1.028 (IQR 0.249) | 902 | 902 | 0.3855 | 0.3845 | 0.9578 | 0.9578 | 0.6582 | 0.6590 |
| Fashion-MNIST 70K | 0.972 (IQR 0.187) | 0.992 (IQR 0.032) | 906 | 906 | 0.3983 | 0.3984 | 0.7838 | 0.7840 | 0.8877 | 0.8879 |
| Heart 60K | 0.886 (IQR 0.020) | 1.022 (IQR 0.080) | 852 | 852 | 0.3422 | 0.3420 | 0.7236 | 0.7246 | 0.7987 | 0.7983 |
| Immune 33K | 0.924 (IQR 0.041) | 1.014 (IQR 0.139) | 637 | 637 | 0.2821 | 0.2820 | 0.9348 | 0.9354 | 0.9511 | 0.9510 |
| Hierarchical Tree 30K | 0.674 (IQR 0.104) | 0.682 (IQR 0.083) | 505 | 505 | 0.1698 | 0.1696 | 1.0000 | 1.0000 | 0.9759 | 0.9765 |
| Hydra 22K | 0.543 (IQR 0.050) | 0.639 (IQR 0.044) | 419 | 419 | 0.4083 | 0.4082 | 0.8743 | 0.8740 | 0.9267 | 0.9272 |
| Mammoth | 0.249 (IQR 0.044) | 0.265 (IQR 0.010) | 234 | 234 | 0.8026 | 0.8036 | 0.9592 | 0.9597 | 0.9816 | 0.9815 |
| Swiss Roll 15K | 0.365 (IQR 0.037) | 0.392 (IQR 0.078) | 371 | 371 | 0.8804 | 0.8794 | 0.9568 | 0.9567 | 0.3870 | 0.3871 |

All 8 of 8 direct benchmarks stay within 0.0011 of 0.14.0 on Recall@15, Purity@15, and Global Sp with identical VRAM. Median wall times add 8.6–135.4 ms across all 8 datasets (`heart` +15%, `immune` +10%, `hydra` +18% beyond spread) where low-degree non-tree patch components are now scored instead of skipped by the removed degree-4 veto.

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in both 0.14.0 and 0.15.0 (0 false triggers on controls).

---

## Independent 21-Dataset Open Benchmark (0.14.0 vs. 0.15.0)

Evaluated on 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator means (5-repeat median):** `mean_recall15` 0.6061 → 0.6057, `mean_trust15` 0.9770 → 0.9770, `mean_cont15` 0.9737 → 0.9737, `mean_global_spearman` 0.7920 → 0.7924, `mean_unroll` 0.9938 → 0.9936, misses vs. openTSNE 4 → 4.
- **20 non-1.3M sets (5 seeds):** Recall@15 -0.00045, Trust@15 -0.00005, Cont@15 -0.00005, Global Sp +0.00043, Purity@15 +0.00018, Centroid Sp +0.00026; 0/50 real false unrolls.
- **Evaluator wall time & memory (5 interleaved repeats):** 166.80 → 168.60 s (165.89–169.42 vs. 164.12–169.15 s); peak VRAM 1977.6 → 1977.6 MiB; peak RSS 21110.7 → 21116.0 MiB.
- **Curved & 1-D stress suite:** 40/40 curved sheets plus 3/3 narrow strips and 3/3 10:1 tall rolls (46/46); 0/20 rings/trefoil; 0/21 1-D curves up to `sigma = 0.35` (fixing 0.14.0's 3/3 false trigger at `sigma = 0.15`).
- **1.3M mouse brain (5× median):** wall 4.249 → 4.407 s (+3.7%), VRAM 1977 → 1977 MiB, R15 0.1296 → 0.1299, T15 0.9515 → 0.9512, C15 0.9367 → 0.9365, Global Sp 0.9138 → 0.9137, p99 36.0 → 36.0, peak bin 427 → 399.
- **13.9M atlas (3 seeds, mean [median]):** wall 36.80 → 36.68 s (36.91 → 36.75 s), VRAM 2167 → 2173 MiB, peak bin 39,948 → 33,363, f4 0.0105 → 0.0087, `alpha_geo = 0.0` (3/3).
- **Depth, shuffle, seed & role-swap nulls:** Depth 0/1 (Jurkat 10×) & 0/3 (Poisson/binary). Shuffle Zeisel 5× 0.97491 → 0.97532, CPU/GPU 0.98257 → 0.98320. Seed 0/5 flips across 10 real sets, PBMC68k R15 SD 0.00090 → 0.00130. Role-swap Jurkat max nov diff 0.313204, `ref_drift = 0.0`; LOCO AUROC 0.9508.
- **Structureless nulls (5× median, 50k / 200k / 400k):** 50D Gauss KS 0.0480→0.0484 / 0.0434→0.0423 / 0.0286→0.0290; 20D disc KS 0.0309→0.0303 / 0.0458→0.0461 / 0.0408→0.0418.
- **Ladder, skewed null & CPU timings:** 50D ladder (50k/250k/2M) peak bin 3→3 / 5→5 / 27→19; 100D `Gamma(0.5)` (65k/200k/400k) KS 0.0865 / 0.0919 / 0.0910 (0/9 false unrolls); epoch 600→700 rotation 0.0392° / 0.1003° / 0.0236°.
- **CPU 4-thread & wide inputs:** 32-D 8 blobs (3× mean, matched Numba cache): N = 2k 3.137→3.084 s, 12k 7.619→7.391 s, 30k 19.950→19.602 s (faster 3/3). Wide D = 36,601 (N = 120): 0.1701 s, finite.

### Independent Sealed-Tier Evaluation (Generation 2: 0.14.0 Slot 2/6 Complete; 0.15.0 Pending)

Evaluated on 28 unseen datasets (18 real including 3 megascale >200k, 10 curved: 6 unrollable and 4 non-unrollable, plus 5 structureless nulls).

On Slot 2/6, **0.14.0** achieved sealed parity with 0.13.0 and 0.12.0 (**0 nominal 95% losses** on all published-CI rows; 0 bootstrap strikes) and **0 of 27** false geodesic activations (6/6 unrollable ≥ 0.90); on open-tier checks vs. 0.13.0, it cut 400k/2M Gauss KS by 71%/50% and 1.3M wall time by 9.9%.

| Method | Real R15 (18) | Real T15 (18) | Real C15 (18) | Real GSp (18) | Real DEMaP (18) | Real P15 (16) | Real CSp (16) | Curved Unroll (6) | Curved R15 (10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.14.0 | **0.2824** | 0.9508 | 0.9459 | **0.8411** | **0.7766** | 0.7886 | **0.7678** | **0.9964** | 0.7799 |
| MERIDIAN 0.13.0 | 0.2818 | 0.9510 | 0.9456 | 0.8409 | 0.7765 | 0.7888 | 0.7663 | **0.9964** | 0.7797 |
| MERIDIAN 0.12.0 | 0.2801 | 0.9512 | 0.9458 | 0.8385 | 0.7737 | 0.7886 | 0.7598 | 0.9922 | **0.7812** |
| AnchorMap 0.2.0 | 0.2691 | 0.9486 | 0.9439 | 0.8151 | 0.7556 | 0.7862 | 0.7470 | 0.2460 | 0.7304 |
| openTSNE | 0.2785 | **0.9559** | 0.9455 | 0.5106 | 0.5475 | **0.7892** | 0.4850 | 0.4272 | 0.7453 |
| UMAP 0.5.11 | 0.1261 | 0.9454 | 0.9459 | 0.5417 | 0.5893 | 0.7731 | 0.5443 | 0.8483 | 0.6490 |
| PyMDE | 0.1157 | 0.9408 | **0.9504** | 0.5543 | 0.6263 | 0.7692 | 0.4882 | 0.4795 | 0.6167 |
| PaCMAP | 0.1068 | 0.9370 | 0.9373 | 0.5779 | 0.6230 | 0.7720 | 0.6096 | 0.3272 | 0.6112 |
| TriMAP | 0.1077 | 0.9326 | 0.9382 | 0.6171 | 0.6111 | 0.7673 | 0.5961 | 0.2808 | 0.5623 |
| PHATE | 0.0857 | 0.8903 | 0.9305 | 0.6217 | 0.6234 | 0.7341 | 0.5804 | 0.8064 | 0.4539 |
| PCA | 0.0240 | 0.8200 | 0.9145 | 0.7256 | 0.6607 | 0.5480 | 0.6180 | 0.2493 | 0.3465 |

On real datasets, 0.14.0 ranks #1 across all 8 incumbents on Global Sp (0.8411), DEMaP (0.7766), mean R15 (0.2824), and mean CSp (0.7678), while trailing openTSNE on Trust@15 (0.9508 vs. 0.9559), PyMDE on Cont@15 (0.9459 vs. 0.9504) and Silhouette (0.0266 vs. 0.1205), and PHATE on K-means ARI (0.2602 vs. 0.3237; 5/8 incumbents higher at 95%).

On curved datasets, 0.14.0 ranks #1 on mean Cont@15 (0.9985), R15 (0.7799), DEMaP (0.7844), and unrolling (0.9964). Earlier Generation 1 sealed tests showed 0.12.0 cut mean GPU VRAM by 51.3% vs. 0.10.1 (837.1 to 407.3 MiB) at parity.

---

## 71-Dataset Benchmark — 0.14.0 vs 0.15.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.14.0, MERIDIAN 0.15.0, and AnchorMap 0.2.0 ran interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; two warmup fits per worker) on one NVIDIA H100 (80 GB HBM3).

Centroid Spearman averages over the 55 non-null datasets in AnchorMap's published 15-method pool. Published competitor rows (`pub.`) report ranks from AnchorMap's published 15-method pool; `H100` rows report same-machine reruns. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.15.0 (seed 0) | 3.7556 (#1) | 4.0176 | **3.4063** (#1) | 0.4895 | **0.4784** | 0.4796 | 0.9576 | 0.9618 | 0.7684 | **0.7369** | **0.8572** | 0.3398 | 0.1262 | 0.286 / 0.460 |
| MERIDIAN 0.15.0 (3-seed) | 3.7714 ± 0.0153 | 4.0481 | 3.4026 | 0.4898 | 0.4786 | 0.4797 | 0.9579 | 0.9618 | 0.7678 | 0.7362 | 0.8568 | 0.3382 | 0.1252 | 0.314 / 0.465 |
| MERIDIAN 0.14.0 (seed 0) | **3.7387** (#1) | 3.9789 | 3.4184 (#1) | **0.4896** | 0.4784 | **0.4799** | **0.9577** | **0.9619** | 0.7680 | 0.7368 | 0.8567 | 0.3355 | 0.1264 | 0.320 / 0.462 |
| MERIDIAN 0.14.0 (3-seed) | 3.7582 ± 0.0241 | 4.0270 | 3.3998 | 0.4896 | 0.4785 | 0.4798 | 0.9580 | 0.9618 | 0.7677 | 0.7362 | 0.8570 | 0.3344 | 0.1251 | 0.309 / 0.454 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4828 | 0.4765 | 0.4732 | 0.9574 | 0.9606 | **0.7712** | 0.7221 | 0.8437 | **0.3487** | **0.1283** | **0.268** / **0.327** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4826 | 0.4764 | 0.4734 | 0.9574 | 0.9606 | 0.7707 | 0.7214 | 0.8384 | 0.3466 | 0.1287 | 0.288 / 0.336 |
| AnchorMap 0.2.0 (pub., s0) | 4.3109 (#2) | 4.3908 | 4.2044 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3154 (#3) | 6.1532 | 4.1983 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.7849 (#4) | 4.9014 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3352 (#5) | **3.4437 (#1)** | 10.1907 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5704 (#6) | 6.4982 | 9.0000 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.15.0 ranks #1 of 15 overall (seed-0 3.7556, 3-seed 3.7714 ± 0.0153 vs. AnchorMap 0.2.0's 4.3042) and sweeps published AnchorMap on **7 of 7** ranking metrics at seed 0, while t-SNE leads on Local Rank (3.4437 vs. 4.0176).

Mean GPU VRAM is 0.432 GB (tied with 0.14.0, below AnchorMap's 0.438 GB; max VRAM is tied with 0.14.0 at 2.325 GB vs. AnchorMap's 1.247 GB).

**Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.15.0 DEMaP 0.9955 and LCMC@10 0.8588 in 0.532 s (0.14.0: 0.9955 / 0.8569 in 0.477 s; AnchorMap 0.2.0: 0.3887 / 0.7878 in 0.257 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.15.0).*

---

## Honest Trade-Offs and Limitations

- **Geodesic scoring cost after removing the degree-4 veto:** Scoring non-tree low-degree patch components adds +11 ms mean on 71 datasets (0.454 → 0.465 s; AnchorMap 0.336 s), 8.6–135.4 ms across all 8 of 8 direct `bench8` sets (`heart` +15%, `immune` +10%, `hydra` +18% beyond spread), and +158 ms (+3.7%) on 1.3M mouse brain (4.249 → 4.407 s).
- **Where 0.15.0 is faster:** 13.9M atlas mean wall time ticks 36.80 → 36.68 s, and CPU 4-thread blobs are faster on all 3 sizes (3.137→3.084, 7.619→7.391, 19.950→19.602 s).
- **Incremental CPU cost:** Single-thread joint `partial_fit` adds +12.5% (1.209 → 1.360 s, reflecting the unified whole-patch objective) and frozen `partial_fit` adds +5.3% (7.302 → 7.690 s).
- **Cluster separation vs. AnchorMap:** AnchorMap 0.2.0 retains a lead on 71-dataset 3-seed K-means ARI (0.3466 vs. 0.3382) and Silhouette (0.1287 vs. 0.1252).
- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **CPU default grid & warm Numba cache:** Default `grid_size = None` uses 256 (N ≤ 16,384) / 512 (N > 16,384) on CPU and 512 in frozen `partial_fit()`. Single-thread CPU determinism (`max_abs_diff = 0.0`) holds on a warm Numba cache.
- **CUDA smoke tests:** `dd`, `:98` (sparse-dense), and `:58` (scale invariance) pass 10/10 on CUDA (min 0.999958 / 0.999966 / 0.999851).
- **Known CUDA smoke variance:** `test_v090_cuda_graph_mesh_parity_and_multigpu` passed 9/10 in 0.14.0 vs. 6/10 in 0.15.0; `blobs8_voids` (`f4 < 0.45`) still flares occasionally (1/199 CUDA+CPU fail; CPU-4T CI passes 161/161).
- **Heavily noisy Swiss roll (`noise1.0`) & novel connected queries:** `noise1.0` stays un-unrolled (`alpha = 0.0`) due to point-local thickness. Use `transform_with_diagnostics()` or `partial_fit(freeze_reference=True)` for novel populations.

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

# MERIDIAN (meridian-embed 0.16.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants; fixed dimensionless constants and sweeps are listed in [`docs/design-constants.md`](docs/design-constants.md).

> Above `atlas_size` (default 200,000), it switches to streaming landmark-atlas projection with frozen Sinkhorn balancing and all-row 512-point chart refinement.

> Both `fit()` and joint `partial_fit(freeze_reference=False)` share the whole-patch population objective; only `metric="precomputed"` and opt-in `compression > 0` use the legacy 64-anchor path. Geodesic unrolling runs for `n_components == 2` only (with selective parent splitting when `alpha_geo > 0`), and CPU fits use IVF k-NN when `len(centroids) > n_probe`.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (see the 0.16.0 tables below for current timings, VRAM, and accuracy). Panel D grey line is a pre-release build before anchoring the CUDA-graph pool, not 0.8.0.*

---

## Highlights in 0.16.0

MERIDIAN 0.16.0 introduces entropy-preserving shared-nearest-neighbor (SNN) cosine distance rescaling inside local affinity calibration, paired with a wider canonical Gaussian shell (`perp = 3 * k_local`) and exact scale ratio `mix = k_local / perp = 1/3` — using zero extra k-NN edges and matching 0.15.1 peak VRAM.

- **Entropy-preserving SNN affinity calibration (`primitives.py`, `_cpu.py`):** Computes exact SNN cosine overlap `S_ij` from an initial Gaussian shell, rescales row-normalized distances `d_eff = d_norm / clamp(S_ij, 1e-6)^0.25`, and calibrates `p_loc` and `p_gauss` (`perp = 3 * k_local`, `mix = 1/3`) while keeping raw `sigma_local` unchanged for OOD calibration.
- **2×2 super-additive synergy:** Widening `perp` and `mix` without SNN hurts 71-dataset Local Rank (3.99 → 4.05) and drops PBMC68k Recall@15 (−0.015), while pairing SNN with `perp = 3 * k_local, mix = 1/3` cuts 3-seed Overall Rank 3.7706 → 3.6230 (−0.1476), Local Rank 4.0352 → 3.7453 (−0.2899), and reaches parity with H100 AnchorMap 0.2.0 on K-means ARI and Silhouette.
- **Bounded VRAM & faster CPU (`primitives.py`, `_cpu.py`, `_metrics.py`):** Uses `int32` scale-proportional GPU chunking (71-dataset mean VRAM 0.433 GB vs. AnchorMap 0.438 GB; max unchanged at 2.325 GB) and a compiled parallel two-pointer CPU kernel (CPU-4T blobs faster 3/3 by 9–19%), keeping PR #15's boolean 2-hop adjacency and dtype guards.
- **Open non-derived / cliff constants (4 — unchanged from 0.15.1):** `_incremental.py:618-619`, `meridian.py:343,345,428`, `ood.py:337` (`gamma = 0.5`), and `geodesic.py:500` (`(1 - H_2(p))^2` exponent `2`). SNN `beta = 0.25` is flat across 0.125/0.25/0.50 (`HARMLESS_FLAT`).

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

## Direct-Path Benchmark: 0.15.1 vs 0.16.0 (NVIDIA H100, 5 Interleaved Repeats)

Measured with default `MERIDIAN(device="cuda", seed=rep)` in one session via persistent pipe workers running strictly interleaved repeats against live 0.15.1 (`main` with PR #15; 1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.15.1 (s) | Time 0.16.0 (s) | VRAM 0.15.1 (MiB) | VRAM 0.16.0 (MiB) | Recall@15 0.15.1 | Recall@15 0.16.0 | Purity@15 0.15.1 | Purity@15 0.16.0 | Global Sp 0.15.1 | Global Sp 0.16.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 0.935 (IQR 0.147) | 0.990 (IQR 0.158) | 902 | 903 | 0.3846 | 0.3884 | 0.9583 | 0.9533 | 0.6587 | 0.6525 |
| Fashion-MNIST 70K | 0.952 (IQR 0.052) | 1.027 (IQR 0.143) | 906 | 906 | 0.3975 | 0.3991 | 0.7834 | 0.7866 | 0.8877 | 0.8861 |
| Heart 60K | 0.885 (IQR 0.044) | 0.941 (IQR 0.157) | 852 | 852 | 0.3408 | 0.3439 | 0.7238 | 0.7250 | 0.7984 | 0.7987 |
| Immune 33K | 0.942 (IQR 0.199) | 0.994 (IQR 0.224) | 637 | 638 | 0.2828 | 0.2846 | 0.9357 | 0.9402 | 0.9515 | 0.9510 |
| Hierarchical Tree 30K | 0.747 (IQR 0.124) | 0.798 (IQR 0.183) | 505 | 505 | 0.1690 | 0.1652 | 1.0000 | 1.0000 | 0.9764 | 0.9757 |
| Hydra 22K | 0.644 (IQR 0.089) | 0.754 (IQR 0.117) | 419 | 418 | 0.4090 | 0.4086 | 0.8740 | 0.8739 | 0.9270 | 0.9274 |
| Mammoth | 0.283 (IQR 0.034) | 0.304 (IQR 0.049) | 234 | 233 | 0.8030 | 0.8086 | 0.9596 | 0.9621 | 0.9815 | 0.9816 |
| Swiss Roll 15K | 0.394 (IQR 0.116) | 0.383 (IQR 0.050) | 371 | 370 | 0.8799 | 0.8872 | 0.9571 | 0.9575 | 0.3871 | 0.3863 |

By 5-repeat medians, Recall@15 rises on 6 of 8 datasets (+0.0073 Swiss Roll, +0.0056 Mammoth; −0.0038 Tree, −0.0003 Hydra) and Purity@15 rises on 5 of 8 (Immune +0.0045; MNIST −0.0050, Tree tied), adding 21–110 ms on 7 of 8 fits at matched VRAM. Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in both 0.15.1 and 0.16.0 (0 false triggers on controls).

---

## Independent 21-Dataset Open Benchmark (0.15.1 vs. 0.16.0)

Evaluated on 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator means (5-repeat median):** `mean_recall15` 0.6056 → 0.6096, `mean_trust15` 0.9769 → 0.9795, `mean_cont15` 0.9737 → 0.9738, `mean_global_spearman` 0.7923 → 0.7916, `mean_unroll` 0.9937 → 0.9946, misses vs. openTSNE 4 → 2.
- **20 non-1.3M sets (5 seeds):** Recall@15 +0.0039, Trust@15 +0.0028, Cont@15 +0.0002, Global Sp -0.0003, Purity@15 -0.0010, Centroid Sp -0.0077; 0/50 real false unrolls.
- **Evaluator wall time & memory (5 interleaved repeats):** 136.93 → 137.18 s; peak VRAM 1978.1 → 1977.8 MiB; peak RSS 21139.8 → 21140.8 MiB.
- **Curved & 1-D stress suite:** 40/40 curved sheets plus 3/3 narrow strips and 3/3 10:1 tall rolls (46/46); 0/20 rings/trefoil; 0/21 1-D curves up to `sigma = 0.35`.
- **1.3M mouse brain (5× median):** wall 4.354 → 4.380 s, VRAM 1977 → 1976 MiB, R15 0.1312 → 0.1304, T15 0.9512 → 0.9513, C15 0.9366 → 0.9359, Global Sp 0.9139 → 0.9151, p99 36.0 → 45.0, peak bin 353 → 458.
- **13.9M atlas (3 seeds, mean [median]):** wall 38.98 → 38.62 s (38.99 → 38.56 s), VRAM 2156 → 2156 MiB, peak bin 36,293 → 54,640, f4 0.0080 → 0.0073, `alpha_geo = 0.0` (3/3).
- **Depth, shuffle, seed & role-swap nulls:** Depth 0/1 (Jurkat 10×) & 0/3 (Poisson/binary). Shuffle Zeisel 5× 0.97589 → 0.98160, CPU/GPU 0.98397 → 0.97569. Seed 0/5 flips across 10 real sets, PBMC68k R15 SD 0.00126 → 0.00128. Role-swap Jurkat max nov diff 0.313204, `ref_drift = 0.0`; LOCO AUROC 0.9508.
- **Structureless nulls (5× median, 50k / 200k / 400k):** 50D Gauss KS 0.0478→0.0479 / 0.0430→0.0435 / 0.0288→0.0375; 20D disc KS cut 36–41% (0.0300→0.0176 / 0.0459→0.0294 / 0.0416→0.0267).
- **Ladder, skewed null & skew1000:** 50D ladder KS 0.0476→0.0479 / 0.0333→0.0380 / 0.0439→0.0610 (peak bin 3→4 / 5→5 / 20→23); 100D `Gamma(0.5)` KS 0.0858→0.0967 / 0.0928→0.0981 / 0.0896→0.0998 (400k peak 23→43, 0/9 false unrolls); 1000:1 skew `G_light` +0.028 (Denyer 0.7926→0.8205, Zeisel 0.7730→0.8027).
- **CPU 4-thread & incremental timings:** 32-D 8 blobs (3× mean, matched Numba cache): N = 2k 4.140→3.347 s, 12k 8.968→7.294 s, 30k 18.998→17.324 s (faster 3/3 by 9–19%). CPU-1T `partial_fit` frozen 4.577→6.444 s, joint 1.386→1.418 s (joint R15 up on hier16 & digits).

### Independent Sealed-Tier Evaluation (Generation 2: 0.15.0 Slot 3/6 Complete; 0.16.0 Slot 4/6 Pending)

Evaluated on 28 unseen datasets (18 real including 3 megascale >200k, 10 curved: 6 unrollable and 4 non-unrollable, plus 5 structureless nulls). **0.16.0** is queued for independent Generation 2 Slot 4/6 blind evaluation; the table below reports the latest completed blind run (0.15.0 Slot 3/6).

On Slot 3/6, **0.15.0** passed with **0 nominal 95% losses on published-CI rows** and 0 strikes vs. 0.14.0 and 0.12.0, cut open-tier noisy-helix false unrolls `4/5 → 0/5`, held **0/27** sealed false unrolls (`6/6 >= 0.90`), and gained on curved `R15 (+0.0013)` / `Global Sp (+0.0014)` at `1.0000×` VRAM (wall +1.5% real, +2.5% curved, +18.5% nulls).

| Method | Real R15 (18) | Real T15 (18) | Real C15 (18) | Real GSp (18) | Real DEMaP (18) | Real P15 (16) | Real CSp (16) | Curved Unroll (6) | Curved R15 (10) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.15.0 (Slot 3/6)** | 0.2820 | 0.9509 | 0.9457 | 0.8408 | **0.7767** | 0.7884 | 0.7646 | 0.9962 | **0.7812** |
| MERIDIAN 0.14.0 | **0.2824** | 0.9508 | 0.9459 | **0.8411** | 0.7766 | 0.7886 | **0.7678** | **0.9964** | 0.7799 |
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

On real datasets, 0.15.0 ranks #1 across all 8 incumbents on Global Sp (0.8408), DEMaP (0.7767), mean R15 (0.2820), and mean CSp (0.7646), while trailing openTSNE on Trust@15 (0.9509 vs. 0.9559), PyMDE on Cont@15 (0.9457 vs. 0.9504) and Silhouette (0.0256 vs. 0.1205), and PHATE on K-means ARI (0.2639 vs. 0.3237).

On curved datasets, 0.15.0 ranks #1 on mean Cont@15 (0.9985), R15 (0.7812), DEMaP (0.7845), and unrolling (0.9962). Earlier Generation 1 sealed tests showed 0.12.0 cut mean GPU VRAM by 51.3% vs. 0.10.1 (837.1 to 407.3 MiB) at parity.

---

## 71-Dataset Benchmark — 0.15.1 vs 0.16.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.15.1, MERIDIAN 0.16.0, and AnchorMap 0.2.0 ran interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; two warmup fits per worker) on one NVIDIA H100 (80 GB HBM3).

Centroid Spearman averages over the 55 non-null datasets in AnchorMap's published 15-method pool. Published competitor rows (`pub.`) report ranks from AnchorMap's published 15-method pool; `H100` rows report same-machine reruns. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.16.0 (seed 0)** | **3.6062** (#1) | 3.7254 | 3.4474 | 0.4857 | **0.4793** | **0.4809** | **0.9602** | **0.9622** | 0.7654 | **0.7393** | 0.8545 | **0.3490** | **0.1345** | 0.365 / 0.516 |
| MERIDIAN 0.16.0 (3-seed) | 3.6230 ± 0.0302 | 3.7453 | 3.4601 | 0.4859 | 0.4794 | 0.4811 | 0.9604 | 0.9621 | 0.7645 | 0.7381 | 0.8553 | 0.3448 | 0.1328 | 0.353 / 0.516 |
| MERIDIAN 0.15.1 (seed 0) | 3.7646 (#1) | 4.0176 | **3.4272** (#1) | **0.4894** | 0.4783 | 0.4796 | 0.9576 | 0.9618 | 0.7683 | 0.7369 | **0.8546** | 0.3361 | 0.1260 | 0.337 / 0.518 |
| MERIDIAN 0.15.1 (3-seed) | 3.7706 ± 0.0115 | 4.0352 | 3.4178 | 0.4896 | 0.4785 | 0.4797 | 0.9580 | 0.9619 | 0.7678 | 0.7362 | 0.8556 | 0.3350 | 0.1252 | 0.341 / 0.517 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4831 | 0.4767 | 0.4738 | 0.9575 | 0.9606 | **0.7706** | 0.7215 | 0.8307 | 0.3427 | 0.1279 | **0.286** / **0.334** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4829 | 0.4766 | 0.4738 | 0.9575 | 0.9607 | 0.7707 | 0.7215 | 0.8331 | 0.3446 | 0.1282 | 0.296 / 0.334 |
| AnchorMap 0.2.0 (pub., s0) | 4.2983 (#2) | 4.4014 | 4.1608 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3395 (#3) | 6.2025 | 4.1889 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8085 (#4) | 4.9472 | 6.9569 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3783 (#5) | **3.5282 (#1)** | 10.1785 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5718 (#6) | 6.4982 | 9.0033 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.16.0 cuts 3-seed Overall Rank by −0.1476 (3.7706 → 3.6230; seed-0 3.6062 vs. AnchorMap's 4.2983) and Local Rank by −0.2899 (4.0352 → 3.7453), sweeps published AnchorMap **7 of 7** at seed 0, and is level with H100 AnchorMap on 3-seed K-means ARI (0.3448 vs. 0.3446) and Silhouette (0.1328 vs. 0.1282), while t-SNE leads Local Rank (3.5282).

Mean GPU wall time is 0.516 s vs. 0.517 s in 0.15.1 (median 0.353 vs. 0.341 s), with mean VRAM 0.433 GB (vs. 0.432 GB in 0.15.1 and 0.438 GB for AnchorMap; max VRAM unchanged at 2.325 GB vs. AnchorMap's 1.247 GB).

**Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.16.0 DEMaP 0.9973 and LCMC@10 0.8692 in 0.627 s (0.15.1: 0.9955 / 0.8581 in 0.557 s; AnchorMap 0.2.0: 0.3891 / 0.7861 in 0.291 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.16.0).*

---

## Honest Trade-Offs and Limitations

- **Direct-fit overhead & high-D null KS:** SNN adds 21–110 ms (median) on 7 of 8 direct fits; 400k/2M 50-D Gauss KS shifts 0.0288→0.0375 / 0.0439→0.0610, `Gamma(0.5)` KS 0.0858–0.0928→0.0967–0.0998, and `blobs8` (`atlas_size=1500`) f4 ≥ 0.45 is 3/10→4/10 (0/15 Gauss false unrolls; 20-D disc KS cut 36–41%).
- **Megascale density, Global Sp & precomputed:** Trades a small 71-dataset Global Sp dip (0.7678→0.7645) and tighter megascale peaks (`1.3M` median 353→458; `13.9M` mean 36,293→54,640) for Local Rank (−0.290), Trust, ARI, and Silhouette gains. AnchorMap stays faster on 71 datasets (0.334 vs. 0.516 s); `metric="precomputed"` clamps `perp` to `k_eff − 1`.
- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **CPU default grid & warm Numba cache:** Default `grid_size = None` uses 256 (N ≤ 16,384) / 512 (N > 16,384) on CPU and 512 in frozen `partial_fit()`. Single-thread CPU determinism (`max_abs_diff = 0.0`) holds on a warm Numba cache; frozen CPU `partial_fit` takes 6.44 vs. 4.58 s.
- **CUDA & CPU test suites:** Full CUDA+CPU pytest passes 211/211 (0 failures) and CPU-4T CI passes 172/172 (39 skipped, 0 failures). Repeatability `dd`, `:98` (sparse-dense), `:58` (scale invariance), and `v090` CUDA-graph parity all pass 10/10 on CUDA (min 0.999991 / 0.999989 / 0.999990 / 0.9843).
- **Heavily noisy Swiss roll (`noise1.0`) & novel connected queries:** `noise1.0` stays un-unrolled (`alpha = 0.0`) due to point-local thickness. Use `transform_with_diagnostics()` or `partial_fit(freeze_reference=True)` for novel populations.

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

## License

MIT License — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

# MERIDIAN (meridian-embed 0.10.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`). It supports streaming dense and sparse CSR datasets, compiled multi-core CPU kernels, and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants. Fixed dimensionless constants are listed in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default 200,000), it switches from all-row optimization to streaming landmark-atlas projection, compactly supported 2D excess-density relaxation, and all-row 512-point local chart refinement.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (not yet re-run for 0.10.0; see the 0.10.0 vs 0.9.2 table below for 0.10.0 timings and accuracy). In panel D, the grey line is a pre-release build before anchoring the CUDA-graph memory pool, not 0.8.0 (whose reserved memory stays flat).*

---


## Known issues (0.10.0)

- **Seed-dependent unrolling on complex curved manifolds:** The geodesic unrolling gate (`alpha_geo`) can toggle on or off depending on the random seed. On the 3.5-turn Swiss roll (`swiss_multiturn_3p5_15k`), seeds 0 and 2 unroll (0.9849 with `alpha_geo` 0.6946; 0.9023 with 0.3985), while seed 1 collapses (0.1513, `alpha_geo` 0.0). On three parallel shells (`three_parallel_shells_50d_15k`), seeds 0 and 1 collapse (0.2627 and 0.2515, `alpha_geo` 0.0; 0.9.2 seed 0 was 0.2644) while seed 2 unrolls (0.9930, `alpha_geo` 0.3769), whereas UMAP (0.9699), PyMDE (0.9990), openTSNE (0.9582), PaCMAP (0.9456), and PHATE (0.9183) all unroll at seed 0.
- **Tall 5:1 Swiss roll not unrolled:** On `swiss_aniso_aspect5_15k`, 0.10.0 fails to unroll on 3 of 3 seeds (0.1870, 0.1999, 0.1875; `alpha_geo` 0.0 on all 3; 0.9.2 seed 0 was 0.1858), vs. UMAP (0.9929), PyMDE (0.9859), PHATE (0.8349), and PaCMAP (0.7035).
- **Trade-offs vs. 0.9.2 on the 21-dataset independent suite and 1.3M cells:** Across 21 independent datasets, 0.10.0 is lower than 0.9.2 on mean global Spearman (−0.0132, 0.7779 to 0.7647) and centroid Spearman over 12 datasets (−0.0647, 0.8685 to 0.8038). On 1.3M real mouse brain cells (`10x_mouse_brain_1p3m`), wall time rises 31.9% (4.82 s to 6.36 s) and probe Trust@15 dips (0.9532 to 0.9504), while peak pixel pileup falls (599 to 345) and Recall@15 rises (0.1234 to 0.1280). Row-shuffle pairwise Spearman also dips slightly (Zeisel 0.9403 to 0.9303; PBMC68k 0.9841 to 0.9818) and Zeisel CPU/GPU parity dips (0.9727 to 0.9654).
- **Depth-axis correlation and approximate invariance:** Real count nulls trigger 0 false unrolling (`alpha_geo` 0.0), but embeddings retain log1p-PCA library-size correlation (Zeisel Poisson max axis |rho| 0.5608; `pure_jurkat` 10x depth ramp 0.4007 vs. raw PCA-2 0.5114). On a role-swap split of `pure_jurkat`, query novelty medians are 0.0949 vs. 0.2453 (exact `ref_drift` = 0.0).

## Highlights in 0.10.0

- **Self-stopping 2D density cap:** Phase-B forward-backward proximal splitting with continuous octave (mipmap) blending and tethered post-projection relaxation (tether radius equal to the k-neighbor 2D atlas disk) unpack dense projection pileups while leaving empty voids untouched and keeping online `transform()` zero-drift in O(1) time per cell.
- **Mass-weighted global correlation on CPU and GPU:** Weighted global-correlation ranks and moments, Kish-scaled landmark counts (64–256 sampled uniformly over the density-tempered atlas), and compiled row-weight support on both CUDA and Numba CPU paths.
- **Triangle-supported geodesic unrolling:** Retains 2-simplex-supported Voronoi corner links while dropping unsupported cross-layer noise bridges, and removes coiled-3D torque between disconnected developable sheets (92/102 on the extended unrolling battery, 0/24 control false triggers, all three `two_rolls+blobs` seeds at or above 0.991; see Known issues for seed-dependent unrolling on multi-turn roll and three-shell manifolds, and failure on a 5:1 tall Swiss roll).
- **Fused 2D CUDA kernels and faster warm direct fits:** Merged 2-octave density-cap kernels (with zero-excess early exit and `rho_pad` reuse), fused spectral multiplication and Parseval-scaled gather, batched row-major `rfft2`, float32 BLAS geodesic triangle check, and in-place gradient buffers keep 0.10.0 no slower than 0.9.2 on any of the 8 standard direct-path datasets (faster on 6 beyond run-to-run SD, within SD on Immune and MNIST; 0.000 to 0.038 s faster at identical peak VRAM; note that on 1.3M-cell megascale data, wall time rose from 4.82 s to 6.36 s). On CUDA, Phase B reuses the repulsion mesh density from the start of the epoch (one sub-step before the Jacobs update); CPU re-deposits.
- **Masked integer distance guard and net-displacement stopping:** Integer `knn_dists` with masks now cast cleanly to float32, and Phase-B self-stopping tracks net 1-epoch displacement while the 2D density cap is active. See [`CHANGELOG.md`](CHANGELOG.md) for full details.

## Highlights in 0.9.0

- **2.03× faster warm GPU runtime:** Capturing steady-state optimization steps in a CUDA graph with a thread-local anchored memory pool and caching kernel spectra cuts median runtime across 71 datasets from 1.085 s to 0.535 s on one NVIDIA H200 (faster on 64 of 71). Reserved memory stays flat at 1,178 MiB across six consecutive 30k fits (515 replays per fit).
- **Measure-preserving megascale atlas:** Streaming atlas selection computes exact full-corpus Chan/Welford mean and scale (Euclidean, in float64 sub-chunks up to 64 MB) and post-stratified Horvitz–Thompson weights in the existing pass. The atlas optimizes the weighted Student-t KL objective with inverse-mass Wasserstein-2 preconditioning on the local force.
- **First-order dual MLS projection:** Out-of-sample `transform()` and atlas placement use a weighted-KDE mode start, Cauchy-IRLS on raw perplexity weights, and dual k×k kernel-ridge Moving Least Squares with continuous OOD attenuation. On a 1D isometric line (k = 15), the midpoint jump drops from 0.687 to 0.006 (108×) and interior MAE drops from 0.184 to 0.005 (38.5×).
- **Disconnected-graph masking and CIC self-energy:** Unreachable pairs in disconnected precomputed graphs are excluded from landmark correlation moments, raising the two-component separation ratio from 2.78 to 6.19. Subtracting exact expected CIC diagonal self-energy lowers weighted 2D partition-sum error to −0.59% on 100:1 log-normal weights while preserving exact zero self-force.
- **Numerical precision and multi-GPU safety:** The dense hybrid-affinity branch now uses 24-step log-space bisection on shifted, span-normalized distances (max weight drift 1.7×10⁻¹⁰ across 10⁻⁶ to 10⁶ scaling), and local charts use 6-step log-space Newton.
  Remaining 32-bit kernel indices are 64-bit with float64 variance accumulation, non-default GPUs (`cuda:1`, `cuda:2`) are guarded cleanly, and opt-in compression uses exact unit d-ball quantile tables.

---

## Direct-Path Benchmark: 0.10.0 vs 0.9.2 (NVIDIA H100, 3 Warm Repeats)

Measured on 0.10.0 vs 0.9.2 with default `MERIDIAN(device="cuda", seed=42)` in one session via two persistent workers running strictly interleaved repeats (1 untimed warmup plus 3 timed repeats per dataset). Mean ± SD across 3 repeats; peak allocated VRAM in MiB is identical on all 8 datasets. Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, seeds 0–2): 92/102 passed, 0/24 control false triggers, `two_rolls+blobs` at or above 0.991 on all three seeds.

| Dataset | 0.9.2 Time (s) | 0.10.0 Time (s) | Delta (s) | Peak VRAM 0.9.2 / 0.10.0 (MiB) | Recall@15 (0.9.2 / 0.10.0) | Purity@15 (0.9.2 / 0.10.0) | Global Sp (0.9.2 / 0.10.0) | Fill 200×200 | Max Bin 200×200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST 70K | 0.992 ± 0.000 | 0.989 ± 0.000 | -0.002 | 2327 / 2327 | 0.3949 / 0.3946 | 0.7860 / 0.7849 | 0.8913 / 0.8914 | 36.4% / 36.7% | 20 / 20 |
| Heart 60K | 1.000 ± 0.001 | 0.985 ± 0.001 | -0.015 | 2016 / 2016 | 0.3428 / 0.3445 | 0.7422 / 0.7430 | 0.7906 / 0.7893 | 9.6% / 10.7% | 78 / 64 |
| Hierarchical Tree 30K | 0.527 ± 0.013 | 0.499 ± 0.000 | -0.028 | 1002 / 1002 | 0.1736 / 0.1831 | 1.0000 / 1.0000 | 0.9693 / 0.9704 | 4.1% / 5.7% | 52 / 38 |
| Hydra 22K | 0.581 ± 0.001 | 0.550 ± 0.001 | -0.032 | 761 / 761 | 0.4086 / 0.4121 | 0.8756 / 0.8755 | 0.9249 / 0.9214 | 5.4% / 6.0% | 41 / 32 |
| Immune 33K | 0.642 ± 0.004 | 0.641 ± 0.007 | -0.000 | 1118 / 1118 | 0.2830 / 0.2902 | 0.9333 / 0.9319 | 0.9450 / 0.9433 | 5.5% / 6.2% | 61 / 64 |
| Mammoth | 0.416 ± 0.008 | 0.378 ± 0.003 | -0.038 | 330 / 330 | 0.8031 / 0.8011 | 0.9644 / 0.9643 | 0.9799 / 0.9798 | 10.3% / 10.4% | 12 / 11 |
| MNIST Digits 70K | 1.006 ± 0.010 | 0.996 ± 0.007 | -0.010 | 2328 / 2328 | 0.3787 / 0.3783 | 0.9542 / 0.9541 | 0.6701 / 0.6698 | 19.1% / 17.6% | 35 / 38 |
| Swiss Roll 15K | 0.431 ± 0.003 | 0.407 ± 0.005 | -0.024 | 490 / 490 | 0.8686 / 0.8721 | 0.9555 / 0.9576 | 0.3791 / 0.3768 | 20.5% / 20.3% | 8 / 9 |

---


## Independent 21-Dataset Open Benchmark (0.10.0 vs. 0.9.2 and Incumbents)

On 21 independent open datasets (strictly paired comparisons, tie tolerance 0.005, 95% bootstrap CI; MERIDIAN and PyMDE on H100 CUDA, UMAP/openTSNE/PaCMAP/TriMap/PHATE on CPU; `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000, exact full-corpus kNN for `recall15`):

- **Neighbor recall (`recall15`) — first overall:** 0.10.0 sweeps UMAP (0.6044 vs. 0.4735, 21 wins / 0 ties / 0 losses), PaCMAP (21/0/0), PyMDE (21/0/0), TriMap (20/0/0, n = 20), and PHATE (20/0/0, n = 20), and edges openTSNE (0.6044 vs. 0.5906, 12/5/4, 95% CI 0.0046 to 0.0242).
- **Centroid ordering (`centroid_spearman`, n = 12) — first overall:** 0.10.0 scores 0.8038 (down from 0.8685 in 0.9.2), ahead of PCA (0.7704), TriMap (0.7611), PaCMAP (0.6802), openTSNE (0.4922), and UMAP (0.2406).
- **Global distances (`global_spearman`, n = 21):** 0.10.0 scores 0.7647 (down from 0.7779 in 0.9.2), ahead of UMAP (0.5042, 19/0/2), openTSNE (17/0/4), PHATE (18/0/2, n = 20; paired mean 0.7573 vs. 0.5078), and PyMDE (19/0/2), and **behind linear PCA** (0.8305 vs. 0.7647, 9 wins / 0 ties / 12 losses).
- **Trustworthiness, neighbor purity, and continuity:** **openTSNE leads** 0.10.0 on `trust15` (0.9809 vs. 0.9761, 0/13/8, 95% CI −0.0073 to −0.0025) and `knn_purity15` (0.8765 vs. 0.8719, n = 12, 0/10/2, 95% CI −0.0113 to −0.0005). **TriMap** (0.9785 vs. 0.9746, n = 20, 95% CI −0.0064 to −0.0012), **PaCMAP** (0.9754 vs. 0.9729, n = 21, 95% CI −0.0048 to −0.0004), and **PyMDE** (0.9755 vs. 0.9729, n = 21, 3/11/7, 95% CI −0.0056 to −0.0001) edge 0.10.0 on `cont15` (TriMap and PHATE were skipped on 1.3M cells due to scale limits).
- **1.3M real mouse brain cells (`10x_mouse_brain_1p3m`, 1,306,127 cells):** 0.10.0 runs in 6.36 s on H100 (vs. 4.82 s in 0.9.2; probe Trust@15 0.9504, Recall@15 0.1280, global Spearman 0.9130 vs. 0.9148 in 0.9.2, peak pixel pileup 345 vs. 599 in 0.9.2), faster than GPU PyMDE (79.9 s, Recall@15 0.0214, MaxPx 1,202), CPU openTSNE (628.5 s, MaxPx 81), PaCMAP (830.6 s, MaxPx 1,229), and single-threaded UMAP (1,096.5 s, Recall@15 0.0183, MaxPx 222). openTSNE (81), PCA (82), and UMAP (222) have lower peak pixel pileup than 0.10.0 (345).
- **Nulls and contracts (0.10.0):** 0 of 5 false unrolling on 50D Gaussian nulls, 0 of 1 on Zeisel Poisson, 0 of 1 on 10x Jurkat depth ramp; exact `ref_drift` = 0.0; `two_rolls+blobs` 5-seed min Spearman lifted from 0.9601–0.9783 (0.9.2) to 0.9938–0.9954 (0.10.0); 4 of 4 wide-input (D = 36,601 and 32,768) CUDA/CPU checks pass.

---

## 71-Dataset Benchmark — Measured on 0.9.0 (15 Methods, NVIDIA H200)

MERIDIAN 0.8.0 and 0.9.0 were evaluated side by side on one NVIDIA H200 GPU across AnchorMap's 71-dataset suite (N = 350 to 100,000, default call `MERIDIAN(device="cuda", seed=0)`). Centroid Spearman is averaged over the exact 55 non-null datasets in AnchorMap's published 15-method pool.

| Method | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Median Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.9.0 | 3.909 (#1) | **4.194** | 3.529 (#1) | **0.4861** | 0.4751 | **0.4766** | **0.9576** | 0.9612 | 0.7689 | 0.7364 | 0.8577 | 0.3357 | 0.1233 | 0.535 s |
| MERIDIAN 0.8.0 | **3.880** | 4.232 | **3.410** | 0.4853 | 0.4744 | 0.4764 | 0.9575 | **0.9616** | 0.7689 | **0.7369** | **0.8642** | 0.3382 | 0.1243 | 1.085 s |
| AnchorMap 0.2.0 (pub.) | 4.256 (#2) | 4.313 | 4.180 | 0.4830 | **0.4765** | 0.4735 | 0.9575 | 0.9607 | **0.7691** | 0.7215 | 0.8449 | **0.3433** | **0.1289** | **0.282 s** |
| NCVis+ (pub.) | 5.276 (#3) | 6.132 | 4.135 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.754 (#4) | 4.863 | 6.941 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.332 (#5) | **3.447 (#1)** | 10.179 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.564 (#6) | 6.488 | 8.999 | — | — | — | — | — | — | — | — | — | — | — |

On the 71-dataset suite, 0.8.0 has slightly better overall (3.880 vs 3.909) and global (3.410 vs 3.529) mean rank—mainly centroid Spearman (0.8577 vs 0.8642; lower on 30 datasets, higher on 14)—while 0.9.0 has slightly better local rank (4.194 vs 4.232) and cuts median warm GPU time in half (1.085 s to 0.535 s; mean 1.200 s to 0.732 s).
Against the 15-method pool, 0.9.0 ranks first overall and leads AnchorMap 0.2.0 on 6 of 7 ranking metrics by mean rank (kNN@10 mean rank is slightly behind AnchorMap).

- **Swiss Roll (N = 20,000):** DEMaP 0.9938 and LCMC@10 0.8558 in 1.25 s (vs 1.51 s for 0.8.0; AnchorMap 0.389 / 0.787).
- **Heavy-tailed outlier sets (H200, 0.9.0 vs 0.8.0):** EMNIST (Sp 0.6956 vs 0.6959, LCMC 0.3379, 1.29 s vs 1.59 s), CNAE-9 (Sp 0.6495 vs 0.6316 on H200 and 0.6221 on H100; centroid Sp −0.163, ARI −0.116, R15 −0.007; 0.31 s vs 0.72 s), Bioresponse (Sp 0.8463 vs 0.8479, 0.42 s vs 0.99 s), Spambase (Sp 0.8110 vs 0.8107, 0.38 s vs 1.45 s), EEG (Sp 0.9104 vs 0.9102, 0.50 s vs 1.10 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.10.0).*

---

## Megascale, Projection, 3D, and OOD Benchmarks — Measured on 0.9.0 (NVIDIA H100)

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

---

## Honest Trade-Offs and Limitations

- **Megascale atlas-point collapse (direct vs megascale mismatch):** On the megascale path, projection pulls many cells onto each atlas atom, so structureless Gaussian blobs appear mottled into small sub-clumps and continuous manifolds such as Fashion-MNIST break into small fragments and beads that do **not** represent distinct sub-populations (the same round beads appear across 100M+ cell atlases). Version 0.10.0 substantially lowers peak pileups relative to 0.9.2, but the artifact is older than 0.10.0 and remains visible; fixing collapse at its source in the projection step is the top priority for the next release.

![Direct vs megascale comparison on 0.10.0](docs/meridian-v010-direct-vs-megascale.png)

*Subtitle codes: `f200` = percent of occupied 200×200 bins, `p99` = 99th-percentile occupied bin count, `max` = peak bin count, `T` = trustworthiness@15, `G` = global Spearman (1 px/bin, zero blur, zero subsampling).*

- **What the 2D density cap costs:** Capping density at twice the global mean ellipse density means 2D map density no longer tracks high-dimensional local density. On a 128.9M-cell multi-species atlas (2,000-cell exact float64 full-corpus scan), Spearman correlation between high-dimensional local density and 2,000×2,000 map pixel count drops from 0.125 to −0.007 (within-lineage median 0.190 to 0.076), and `Sp(d15_X, d15_Y)` shifts from −0.019 to −0.127. On a 119.8M-cell mammalian atlas, pixel-count Spearman drops from 0.117 to 0.008 and `Sp(d15_X, d15_Y)` shifts from −0.036 to −0.130. In addition, where thin filaments exceed the cap on dense atlases, most widen into rounded blobs rather than staying thin filaments. On the 8 standard direct-path datasets, global Spearman dips slightly on 6 of 8 (worst −0.0035 on Hydra 22k) while Recall@15 rises on 5 of 8 (worst −0.0020 on Mammoth). Across the broader 21-dataset independent suite, global Spearman fell from 0.7779 to 0.7647 and centroid Spearman (n = 12) fell from 0.8685 to 0.8038.

- **Wide and megascale projection overhead:** First-order dual k×k Moving Least Squares adds per-query neighbor gathers and solves during `project_atlas`. On H100, 10M × 50 takes 13.58 s (vs 10.69 s in 0.8.0), 1M × 50 takes 4.73 s (vs 3.98 s; R15 0.0424 vs 0.0575; peak VRAM 6.87 GB vs 6.47 GB), and uniform random sparse CSR 300k × 2,000 takes 58.23 s (vs 12.28 s; 4.16 GB VRAM).
- **Imbalanced 20k × 32 benchmark:** Atlas global Spearman is slightly lower than 0.8.0 (0.844 vs 0.852 at 2k; 0.846 vs 0.847 at 5k), and direct-fit global Spearman also fell (0.856 vs 0.881). At 5k, rare-niche R15 (0.889 vs 0.864) and area-per-cell CV (0.349 vs 0.365) improved; overall R15 is slightly lower (0.111 vs 0.124 at 2k; 0.135 vs 0.143 at 5k) and 2k area-per-cell CV is higher (0.481 vs 0.403).
- **Centroid Spearman dip on the 71-dataset suite:** Centroid Spearman dropped on 30 datasets vs rising on 14 (mean 0.8577 vs 0.8642), including drops on `llm_emotion` (−0.168), `cnae9` (−0.163), and `micromass` (lower on all metrics). K-means ARI (0.3357) and Silhouette (0.1233) remain near 0.8.0 (0.3382 / 0.1243) and AnchorMap (0.3433 / 0.1289).
- **Warm GPU latency vs AnchorMap:** Median time across the 71-dataset suite is 0.535 s on H200 (2.03× faster than 0.8.0), still slower than AnchorMap 0.2.0 (0.282 s) due to exact multi-scale k-NN and early refresh epochs.
- **Novel connected queries:** Connected queries are placed by the weighted-KDE + dual MLS step (with OOD attenuation reverting far queries to their local mode, zero open-space ray displacement). Use `novelty` / `in_dist_support` diagnostics or `partial_fit(freeze_reference=True)` to separate novel populations.
- **Numeric parity:** PyTorch reference, fused CUDA, and Numba CPU kernels agree within stated tolerances rather than bit-for-bit across hardware; CUDA-graph replay matches eager execution on `har` (10k) with pairwise distance Spearman 0.9992.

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

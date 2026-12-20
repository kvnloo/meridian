# MERIDIAN (meridian-embed 0.10.1)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`). It supports streaming dense and sparse CSR datasets, compiled multi-core CPU kernels, and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants. Fixed dimensionless constants are listed in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default 200,000), it switches from all-row optimization to streaming landmark-atlas projection and all-row 512-point local chart refinement.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (not yet re-run for 0.10.1; see the 0.10.1 direct-path table below for 0.10.1 timings and accuracy). In panel D, the grey line is a pre-release build before anchoring the CUDA-graph memory pool, not 0.8.0 (whose reserved memory stays flat).*

---


## Release notice (0.10.1) — withdrawal of 0.10.0 cap and unrolling changes

MERIDIAN 0.10.1 is a clean put-back patch with no new algorithmic code:

- **2D Cartesian density cap withdrawn:** Every line of the 0.10.0 density cap (`density_cap_step_2d`, `stream_density_cap_2d`, the `exact_small` disable on N ≤ 3,072, and `reuse_rho=True`) is reverted back to 0.9.2. The cap drew axis-aligned stripes across thin filaments, imprinted a four-fold lattice pattern on clustered layouts separated by voids, and flattened high-dimensional density contrast.
- **0.10.0 geodesic unrolling change withdrawn:** `geodesic.py` is reverted verbatim to 0.9.2. Triangle edge rescue let closed 1D loops pass the neighbor-count check and register as flat sheets, and the orientation-averaged cross-component distance collapsed nested rings onto a shared center and shifted relative positions between separate objects.
- **What stays from 0.10.0:** Mass-weighted global correlation on CPU and GPU (with Kish-scaled landmark count 64–256 on weighted atlases), the fused 2D FFT spectral-multiply and Parseval-scaled gather CUDA kernels, and the integer `knn_dists` mask cast guard.
- **What returns temporarily (fixed at the source in 0.11.0):** Megascale projection pile-ups and the bent two-rolls case (`two_rolls+blobs`) are back at their 0.9.2 levels and are being fixed at their root causes (anchor-point collapse inside placement and a continuous, dimension-aware unrolling decision).

## Known issues (0.10.1)

- **Megascale atlas-point pile-ups (returned to 0.9.2 level):** With the 0.10.0 density cap withdrawn, streaming projection still concentrates dense populations onto individual atlas atoms, leaving sharp peak bins on 100M+ cell atlases and mottled Gaussian blobs (see Honest Trade-Offs and Limitations below).
- **Bent two-rolls+blobs case (returned to 0.9.2 level):** On the extended unrolling battery (seeds 0–2, same-session saved run), 0.10.1 passes 91/102 (0.9.2: 90/102, 90–91 across runs; 0.10.0: 92/102; 0/24 controls failed on all three), with `two_rolls+blobs` roll-1 Spearman 0.9546, 0.4031, and 0.8175 (0.9.2: 0.9545, 0.4255, 0.8172; 0.10.0: 0.9970, 0.9913, 0.9980). On the 21-dataset independent suite's `two_rolls_blobs` fixture (seeds 0–4), seeds 0, 1, 2, and 4 span 0.9612–0.9841 in 0.10.1 (0.9.2: 0.9601–0.9838; 0.10.0: 0.9935–0.9982), while seed 3 roll 2 drops to 0.2743 in 0.10.1 (0.2762 in 0.9.2, 0.2704 in 0.10.0).
- **Seed-dependent unrolling on complex curved manifolds (pre-existing):** The binary geodesic unrolling hinge (`alpha_geo`) can toggle on or off across seeds (6 of 12 curved seed runs reach unroll ≥ 0.90 in 0.9.2, 0.10.0, and 0.10.1), including `swiss_multiturn_3p5_15k` and `three_parallel_shells_50d_15k`.
- **Tall 5:1 Swiss roll not unrolled (pre-existing):** On `swiss_aniso_aspect5_15k`, `alpha_geo` stays 0.0 (unroll 0.1863 at seed 0 in 0.10.1, 0.1858 in 0.9.2).
- **Depth-axis correlation and approximate invariance (pre-existing):** Real count nulls trigger 0 false unrolling (`alpha_geo` = 0.0), while log1p-PCA library-size correlation remains visible on embedding axes. On the same-harness full evaluator, Zeisel row-shuffle pairwise Spearman is 0.9432 in 0.10.1 (0.9316 in 0.10.0; 0.9428 in 0.9.2; the prior independent audit reported 0.9303 in 0.10.0 and 0.9403 in 0.9.2).

## Highlights in 0.10.1

- **Removed the 0.10.0 band-limited four-fold grid peak:** On a 14.3M-cell multi-species atlas (3 seeds 42–44, 2048×2048 density FFT), mean four-fold angular power at 6.5–10.6 bins drops from 0.1418 in 0.10.0 back to 0.0505 in 0.10.1 (0.9.2: 0.0514; 0.9.0: 0.0449). On 2M structureless isotropic Gaussian blobs (16 clusters with voids, 3 seeds), it drops from 0.1433 back to 0.0423 (0.9.2: 0.0686); secondary 3-seed blob statistics carry wider variance and are not resolved at n = 3 (max-band four-fold 0.109 / 0.153 / 0.186, island two-fold 0.222 / 0.471 / 0.390, island four-fold 0.305 / 0.363 / 0.464 for 0.9.2 / 0.10.0 / 0.10.1). Single isotropic Gaussians (0.0400) and uniform 2D discs (0.0385) remain flat.
- **Restored independent-suite global and centroid ordering:** Across 21 independent open datasets, 0.10.1 restores mean global Spearman from 0.7654 (0.10.0) to 0.7777 (0.9.2: 0.7775) and mean centroid Spearman (n = 12) from 0.8048 to 0.8675 (0.9.2: 0.8661), including nested 3D rings (0.500 to 1.000, `alpha_geo` 0.4565 to 0.0), Zeisel (0.5195 to 0.5805), COIL-20 (0.8139 to 0.8372), and Zeisel CPU/GPU parity (0.9628 to 0.9749).
- **Faster warm direct fits from fused 2D FFT/gather kernels:** With the density cap removed and the fused `rfft_spec_2d_cuda` and `cic_gather_2d_z_cuda` kernels kept, 0.10.1 is faster than both 0.9.2 and 0.10.0 on all 8 standard datasets (0.024 to 0.054 s faster than 0.9.2; 0.018 to 0.045 s faster than 0.10.0) at identical peak VRAM.
- **Restored density contrast with higher megascale global correlation:** Retained mass-weighted LMC keeps megascale global Spearman above 0.9.2 while restoring high-dimensional density tracking (on the 128.9M-cell atlas, pixel-count Spearman returns from −0.0112 to +0.0790 and global Spearman rises from 0.7291 to 0.7358; on the 119.8M-cell atlas, pixel-count Spearman returns from −0.0016 to +0.1129).
- **Withdrawal, 1D-ring, and structureless-input tests:** Added regression guards asserting the 0.10.0 density-cap entry points are absent and that 1D-ring chord rescue does not flatten 1D rings (both fail on 0.10.0), plus a unit-scale (N = 8,000–12,000) structureless-input smoke guard with positive synthetic lattice and stripe controls (the 0.10.0 G = 1024 grid imprint appears at 2M–14.3M scale and is checked in the release-gate metrics file).

## Highlights in 0.9.0

- **2.03× faster warm GPU runtime:** Capturing steady-state optimization steps in a CUDA graph with a thread-local anchored memory pool and caching kernel spectra cuts median runtime across 71 datasets from 1.085 s to 0.535 s on one NVIDIA H200 (faster on 64 of 71). Reserved memory stays flat at 1,178 MiB across six consecutive 30k fits (515 replays per fit).
- **Measure-preserving megascale atlas:** Streaming atlas selection computes exact full-corpus Chan/Welford mean and scale (Euclidean, in float64 sub-chunks up to 64 MB) and post-stratified Horvitz–Thompson weights in the existing pass. The atlas optimizes the weighted Student-t KL objective with inverse-mass Wasserstein-2 preconditioning on the local force.
- **First-order dual MLS projection:** Out-of-sample `transform()` and atlas placement use a weighted-KDE mode start, Cauchy-IRLS on raw perplexity weights, and dual k×k kernel-ridge Moving Least Squares with continuous OOD attenuation. On a 1D isometric line (k = 15), the midpoint jump drops from 0.687 to 0.006 (108×) and interior MAE drops from 0.184 to 0.005 (38.5×).
- **Disconnected-graph masking and CIC self-energy:** Unreachable pairs in disconnected precomputed graphs are excluded from landmark correlation moments, raising the two-component separation ratio from 2.78 to 6.19. Subtracting exact expected CIC diagonal self-energy lowers weighted 2D partition-sum error to −0.59% on 100:1 log-normal weights while preserving exact zero self-force.
- **Numerical precision and multi-GPU safety:** The dense hybrid-affinity branch now uses 24-step log-space bisection on shifted, span-normalized distances (max weight drift 1.7×10⁻¹⁰ across 10⁻⁶ to 10⁶ scaling), and local charts use 6-step log-space Newton. Remaining 32-bit kernel indices are 64-bit with float64 variance accumulation, non-default GPUs (`cuda:1`, `cuda:2`) are guarded cleanly, and opt-in compression uses exact unit d-ball quantile tables.

---

## Direct-Path Benchmark: 0.9.2 vs 0.10.0 vs 0.10.1 (NVIDIA H100, 3 Warm Repeats)

Measured with default `MERIDIAN(device="cuda", seed=42)` in one session via persistent pipe workers running strictly interleaved repeats (1 untimed warmup plus 3 timed repeats per dataset; mean ± sample SD). Peak allocated VRAM (MiB) is identical across 0.10.0 and 0.10.1 on all 8 datasets. Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, seeds 0–2, same-session saved logs): 91/102 in 0.10.1, 90/102 in 0.9.2 (90–91 across runs), 92/102 in 0.10.0; 0/24 control false triggers on all three.

| Dataset | Time 0.9.2 (s) | Time 0.10.0 (s) | Time 0.10.1 (s) | Peak VRAM (MiB) | Recall@15 0.9.2 | Recall@15 0.10.0 | Recall@15 0.10.1 | Purity@15 0.9.2 | Purity@15 0.10.1 | Global Sp 0.9.2 | Global Sp 0.10.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST 70K | 0.987 ± 0.003 | 0.994 ± 0.002 | 0.949 ± 0.001 | 2326 | 0.3958 | 0.3972 | 0.3968 | 0.7875 | 0.7888 | 0.8909 | 0.8910 |
| Heart 60K | 1.000 ± 0.003 | 0.996 ± 0.009 | 0.969 ± 0.003 | 2016 | 0.3395 | 0.3420 | 0.3406 | 0.7401 | 0.7404 | 0.7915 | 0.7912 |
| Hierarchical Tree 30K | 0.539 ± 0.001 | 0.521 ± 0.011 | 0.485 ± 0.001 | 1003 | 0.1725 | 0.1835 | 0.1747 | 1.0000 | 1.0000 | 0.9691 | 0.9691 |
| Hydra 22K | 0.578 ± 0.001 | 0.559 ± 0.002 | 0.541 ± 0.004 | 762 | 0.4129 | 0.4148 | 0.4123 | 0.8800 | 0.8791 | 0.9239 | 0.9234 |
| Immune 33K | 0.646 ± 0.002 | 0.656 ± 0.035 | 0.622 ± 0.019 | 1119 | 0.2842 | 0.2896 | 0.2837 | 0.9307 | 0.9311 | 0.9453 | 0.9451 |
| Mammoth | 0.401 ± 0.002 | 0.394 ± 0.002 | 0.375 ± 0.003 | 329 | 0.8022 | 0.7993 | 0.8023 | 0.9661 | 0.9653 | 0.9803 | 0.9805 |
| MNIST Digits 70K | 0.996 ± 0.000 | 1.003 ± 0.001 | 0.959 ± 0.003 | 2326 | 0.3777 | 0.3774 | 0.3782 | 0.9547 | 0.9548 | 0.6754 | 0.6754 |
| Swiss Roll 15K | 0.424 ± 0.002 | 0.415 ± 0.000 | 0.395 ± 0.001 | 490 | 0.8691 | 0.8708 | 0.8706 | 0.9558 | 0.9558 | 0.3866 | 0.3866 |

---

## Independent 21-Dataset Open Benchmark (0.10.1 vs. 0.10.0, 0.9.2, and Incumbents)

On 21 independent open datasets (seed 0, H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000 and exact full-corpus kNN for `recall15`):

- **0.9.2 vs. 0.10.0 vs. 0.10.1 means (same-harness full evaluator):** `mean_global_spearman` is 0.7775 / 0.7654 / 0.7777; `mean_recall15` is 0.6026 / 0.6044 / 0.6019; `mean_trust15` is 0.9762 / 0.9762 / 0.9762; `mean_cont15` is 0.9728 / 0.9729 / 0.9727; `mean_unroll` is 0.7325 / 0.7385 / 0.7335. Companion `mean_centroid_spearman` (n = 12 labeled datasets, same-session run): 0.8661 / 0.8048 / 0.8675.
- **1.3M real mouse brain cells (`10x_mouse_brain_1p3m`, 1,306,127 cells, same-session H100 re-run):** 0.10.1 averages 4.522 s across 3 warm repeats (0.10.0: 4.543 s; 0.9.2: 4.508 s), with probe Trust@15 0.9517, Cont@15 0.9374, Recall@15 0.1257 (0.10.0: 0.1275; 0.9.2: 0.1245), global Spearman 0.9138, and peak 1000×1000 bin count 898 (0.10.0: 494; 0.9.2: 1202). *(For continuity with the prior independent audit reported in 0.10.0, that separate single-shot run recorded 6.36 s / 4.82 s and peak bin 345 / 599 for 0.10.0 / 0.9.2.)*
- **Incumbent context (measured on 0.10.0 vs. CPU incumbents / GPU PyMDE in the independent audit):** MERIDIAN ranks first on `recall15` and `centroid_spearman` (with 0.10.1 lifting centroid ordering further to 0.8675), while linear PCA leads `global_spearman` (0.8305), openTSNE leads `trust15` (0.9809) and `knn_purity15` (0.8765, n = 12), and TriMap (0.9785, n = 20), PyMDE (0.9755, n = 21), and PaCMAP (0.9754, n = 21) edge MERIDIAN on `cont15`.
- **Nulls and invariance (0.10.1):** 0/5 false unrolling on 50D Gaussian nulls, 0/1 on 10x Jurkat depth ramp, exact `ref_drift` = 0.0, Zeisel row-shuffle pairwise Spearman 0.9432 (0.10.0: 0.9316; 0.9.2: 0.9428; same-harness full evaluator), PBMC68k row-shuffle 0.9830 (0.10.0: 0.9821; 0.9.2: 0.9846), Zeisel CPU/GPU parity 0.9749 (0.10.0: 0.9628; 0.9.2: 0.9676).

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

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.10.1).*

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

- **Megascale atlas-point collapse and pile-ups:** On the megascale path, streaming projection pulls many cells onto individual atlas atoms without inter-query repulsion, so structureless Gaussian blobs appear mottled and 100M+ cell atlases retain dense peak bins (138,078 max on 2000×2000 and 10.28% of cells in bins >10k on a 128.9M-cell atlas; 85,841 max and 7.50% >10k on a 119.8M-cell atlas, comparable to 0.9.2). The 2D Cartesian density cap introduced in 0.10.0 was withdrawn in 0.10.1 because it produced axis-aligned stripes and a four-fold grid imprint (0.1418 vs. 0.0505 on a 14.3M-cell atlas) and flattened density; fixing collapse at its source in projection is the top priority for 0.11.0.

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

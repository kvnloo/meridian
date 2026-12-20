# MERIDIAN (meridian-embed 0.11.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds high-dimensional tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or arbitrary d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`). It supports streaming dense and sparse CSR datasets, compiled multi-core CPU kernels, and zero-drift inductive `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants. Fixed dimensionless constants are listed in [`docs/design-constants.md`](docs/design-constants.md). Above `atlas_size` (default 200,000), it switches from all-row optimization to streaming landmark-atlas projection and all-row 512-point local chart refinement.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (not yet re-rendered for 0.11.0; see the 0.11.0 tables below for current timings and accuracy). In panel D, the grey line is a pre-release build before anchoring the CUDA-graph memory pool, not 0.8.0 (whose reserved memory stays flat).*

---

## Highlights in 0.11.0

0.11.0 keeps 0.10.1's exact global-Z repulsion, `grid_size = 512`, and Phase-B `c_tail = 0.010` untouched (every dataset where unrolling does not fire produces bit-identical output to 0.10.1 on warm-cache single-thread CPU, `max_abs_diff = 0.0`). It is also **10.7% faster overall** on the 71-dataset benchmark suite (mean 0.5775 s to 0.5156 s) and delivers three focused improvements:

- **Seed-independent, dimension-aware, device-batched geodesic unrolling (`geodesic.py`, `meridian.py`, `_incremental.py`):** Splits Euclidean Voronoi patches into within-patch mutual-kNN connected components (`>= 4` points) using a cached Numba union-find with min-index roots, computes thickness as the geometric mean of point-local and centroid-neighborhood ratios via zero-fixed-D smaller-side `float64` batching (covariance `D × D` when `n_p >= D`, zero-padded Gram `n_p × n_p` when `n_p < D`, chunked by `free_vram // 8` on CUDA / 128 MiB on CPU), uses sparse mutual-edge counts and lazy distance evaluation with a topological early exit (`MIN_SHEET_MEDIAN_DEG = 4.0`, cutting false triggers on nested 3D rings 3/10 to 0/10 and trefoil knot 10/10 to 0/10), runs classical MDS and SMACOF in CUDA `float64` (10-step convergence sync; both CPU and CUDA truncate the Laplacian pseudoinverse at `1e-12` to eliminate null-mode amplification; CPU keeps covariance-side patches on the single-patch BLAS `pc.T @ pc` path), symmetrizes the pairwise `T_mat` blend, and uses orientation-averaged anchor distances solely to initialize multi-component `Z0` while keeping cross-component distances strictly ambient Euclidean. Passes **12/12** curved seed runs on the frozen evaluator (up from 6/12), **40/40** across 10 seeds each on the four curved manifolds (up from 16/40), and **96/102** on the extended unrolling battery (up from 91/102; 0/24 control false triggers).
- **Joint `partial_fit(freeze_reference=False)` support for unrolling sheets (`_incremental.py`):** Adopts the split patches, strips internal helper keys before storing `geodesic_diag_`, and applies the same symmetric pairwise blend as `fit()` — keeping post-update unrolling Spearman at 0.9998 (standard roll), 0.9928 (5:1 tall roll, vs. 0.1433 in 0.10.1), and 0.9980 (multi-turn roll, vs. 0.1736).
- **Empty `(N, 0)` latent handling and kernel fixes (`meridian.py`, `anndata.py`, `_opt_cuda.py`, `primitives.py`):** Dense and sparse CSR inputs with zero features emit a `UserWarning`, set `has_latent_structure_ = False`, and return an empty `(N, 0)` float32 embedding with no invented layout (preserved across `transform`, `transform_with_diagnostics`, `partial_fit`, `save`/`load`, and `embed_anndata`). Widened `rfft_spec_2d` CUDA offset arithmetic to 64-bit, checked `cic_gather_2d_cuda`'s return value before returning, removed unreachable buffer allocation lines, and replaced the 3D broadcast during fragment reattachment with chunked Gram distances.
- **Open constant cliffs remaining:** 3 — (1) `src/meridian/_incremental.py:605-606` `[cap // 10, cap // 2]` quota clamp in bounded `_partial_fit_joint`; (2) `src/meridian/meridian.py:300,302,344` Phase-B `c_tail = 0.010` coercive tail weight; (3) `src/meridian/geodesic.py:36` `MIN_SHEET_MEDIAN_DEG = 4.0` topological degree guard (0.5× gives trefoil false positives; 1.5×/2× drops 2D sheets). The Kish landmark bounds (64–256) were swept at 0.5×/1×/2× (0.7207 / 0.7420 / 0.7490 weighted global Spearman; smooth monotone, no cliff; recorded in [`docs/design-constants.md`](docs/design-constants.md)).

---

## Direct-Path Benchmark: 0.10.1 vs 0.11.0 (NVIDIA H200, 5 Warm Repeats)

Measured with default `MERIDIAN(device="cuda", seed=42)` in one idle-GPU session via persistent pipe workers running strictly interleaved repeats (1 untimed warmup plus 5 timed repeats per dataset; median and IQR). Peak allocated VRAM (MiB) matches 0.10.1 within 0.25 MiB on all 8 datasets (identical on 6, lower by 0.25 MiB on 2). Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, seeds 0–2): 96/102 in 0.11.0 vs. 91/102 in 0.10.1 (0/24 control false triggers on both; `two_rolls+blobs` roll-1 Spearman 0.9768 / 0.9474 / 0.9379 vs. 0.9546 / 0.4031 / 0.8175; remaining 6 misses are `noise1.0` seeds 0–2, `s_curve` seed 0 at Spearman 0.9986 with `alpha` 0.5825 below the battery's 0.60 check, and `two_rolls+blobs` seeds 1–2 at roll-1 Spearman 0.9474 / 0.9379 just below 0.95 with roll-2 0.9810 / 0.9866 and `blob_rel_radius` 0.338 / 0.340).

| Dataset | Time 0.10.1 (s) | Time 0.11.0 (s) | Peak VRAM (MiB) | Recall@15 0.10.1 | Recall@15 0.11.0 | Purity@15 0.10.1 | Purity@15 0.11.0 | Global Sp 0.10.1 | Global Sp 0.11.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion-MNIST 70K | 0.919 (IQR 0.002) | 0.962 (IQR 0.004) | 2325 | 0.3960 | 0.3957 | 0.7882 | 0.7881 | 0.8908 | 0.8910 |
| Heart 60K | 0.961 (IQR 0.010) | 0.860 (IQR 0.006) | 2016 | 0.3403 | 0.3400 | 0.7402 | 0.7404 | 0.7912 | 0.7912 |
| Hierarchical Tree 30K | 0.499 (IQR 0.001) | 0.539 (IQR 0.001) | 1001 | 0.1739 | 0.1739 | 1.0000 | 1.0000 | 0.9683 | 0.9691 |
| Hydra 22K | 0.548 (IQR 0.003) | 0.489 (IQR 0.001) | 760 | 0.4113 | 0.4114 | 0.8795 | 0.8796 | 0.9239 | 0.9239 |
| Immune 33K | 0.605 (IQR 0.000) | 0.568 (IQR 0.006) | 1118 | 0.2839 | 0.2834 | 0.9299 | 0.9311 | 0.9450 | 0.9454 |
| Mammoth | 0.385 (IQR 0.001) | 0.384 (IQR 0.000) | 329 | 0.7997 | 0.8014 | 0.9657 | 0.9661 | 0.9802 | 0.9803 |
| MNIST Digits 70K | 0.931 (IQR 0.001) | 0.963 (IQR 0.005) | 2326 | 0.3774 | 0.3773 | 0.9544 | 0.9547 | 0.6754 | 0.6754 |
| Swiss Roll 15K | 0.405 (IQR 0.004) | 0.395 (IQR 0.002) | 490 | 0.8702 | 0.8691 | 0.9558 | 0.9576 | 0.3866 | 0.3862 |

---

## Independent 21-Dataset Open Benchmark (0.10.1 vs. 0.11.0)

On 21 independent open datasets (seed 0, NVIDIA H200 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000 and exact full-corpus kNN for `recall15`):

- **0.10.1 vs. 0.11.0 means (full evaluator):** `mean_recall15` rises from 0.6019 to 0.6038; `mean_trust15` rises from 0.9762 to 0.9769; `mean_cont15` rises from 0.9727 to 0.9733; `mean_global_spearman` rises from 0.7777 to 0.7861; `mean_unroll` rises from 0.7335 to 0.9834 (**12/12** curved seed runs ≥ 0.90 vs. 6/12). Companion `mean_centroid_spearman` (n = 12 labeled datasets): 0.8675 to 0.8577 (nested rings 1.000 to 1.000, two rolls + blobs 0.964 to 0.914, three parallel shells 0.968 to 0.861 once unrolled; trefoil knot 3D global Spearman 0.6529 to 0.9761). Across 5 interleaved idle-GPU repeats, full-evaluator wall time median is 159.27 s vs. 156.03 s for 0.10.1 (an earlier shared-GPU run measured 168.07 s vs. 144.98 s).
- **Incumbent context (measured on 0.10.1 in the independent benchmark; 0.11.0 external run pending):** On the 21 open sets, MERIDIAN leads `recall15` (0.6025 vs. openTSNE 0.5906, AnchorMap 0.2.0 0.5783) and `unroll_any` (0.7321 in 0.10.1, 0.9834 here, vs. AnchorMap 0.3306), while linear PCA / AnchorMap lead `global_spearman` (AnchorMap 0.8618 vs. 0.7777; on 11 real open sets MERIDIAN leads 0.8427 vs. 0.8283), openTSNE leads `trust15` (0.9809), AnchorMap leads `knn_purity15` (0.8772) and `centroid_spearman` (0.8707), and PyMDE (0.9755), PaCMAP (0.9754), and UMAP (0.9745) edge MERIDIAN on `cont15` (0.9726). On 16 unseen real datasets (0.10.1 vs. AnchorMap 0.2.0), MERIDIAN leads `global_spearman` (0.9011 vs. 0.8854, 15W/0T/1L), ties `recall15` (0.3649 vs. 0.3637, 4W/12T/0L), `trust15` (0.9732 vs. 0.9724), `cont15` (0.9654 vs. 0.9666), and `knn_purity15` (0.8731 vs. 0.8734), trails unweighted `centroid_spearman` (0.8141 vs. 0.8324, 8W/0T/4L; 6-study 0.8855 vs. 0.8567), and leads on 1.3M mouse brain (4.60 vs. 8.65 s, recall 0.126 vs. 0.087, global 0.914 vs. 0.874), while AnchorMap is faster and leaner on small/medium datasets (0.41 vs. 0.63 s mean, 345 vs. 837 MB VRAM; AnchorMap has no `transform()` and rejects sparse CSR).
- **Curved-manifold 10-seed stability (0.11.0 vs. 0.10.1):** `swiss_aniso_aspect5_15k` 10/10 (0.9936–0.9992, vs. 0/10), `swiss_multiturn_3p5_15k` 10/10 (0.9937–0.9982, vs. 4/10), `three_parallel_shells_50d_15k` 10/10 (0.9033–0.9561, vs. 3/10), and `two_rolls_blobs_buckling_5seeds` 10/10 (0.9654–0.9852, vs. 9/10); `concentric_rings_3d_10k` 0/10 false triggers (vs. 3/10); `trefoil_knot_3d_10k` 0/10 false triggers (vs. 10/10).
- **1.3M real mouse brain cells (`10x_mouse_brain_1p3m`, 1,306,127 cells):** Across 5 strictly interleaved warm repeats, 0.11.0 median wall time is 4.490 s (0.10.1: 4.503 s), peak 1000×1000 bin count 841 (0.10.1: 932), and global Spearman 0.91366 (0.10.1: 0.91384); frozen evaluator Trust@15 0.9517, Cont@15 0.9380, Recall@15 0.1259.
- **Nulls, confinement, and invariance (all 5 classes):** On 6/6 warm-cache single-thread CPU datasets where unrolling does not fire (`zeisel`, `tian5cl`, `denyer`, `coil20`, `gauss_50d_2k`, `disc_2d_2k`), 0.11.0 is bit-identical to 0.10.1 (`max_abs_diff = 0.0`). On 10/10 CUDA real datasets, `alpha_geo = 0.0` on both versions and pairwise Spearman between 0.10.1 and 0.11.0 matches 0.10.1's own repeat-to-repeat spread (CUDA atomic non-determinism). Depth: 0/1 false unrolling on 10x Jurkat depth ramp. Shuffle: Zeisel row-shuffle 0.9510 (0.10.1: 0.9432), 5-repeat CPU/GPU median 0.96639 (0.10.1: 0.96668). Seed (5 seeds, real data): 0/5 unrolling flips on Zeisel, Tian 5-class, and PBMC68k (68,579 cells; 5-repeat median Recall@15 SD 0.00674 vs. 0.00727); 0/5 false unrolling on 50D Gaussian. Role-swap: 5-split 50/50 Jurkat novelty mean abs diff 0.18528 (identical to 0.10.1), `ref_drift = 0.0`. Structureless 50D Gaussian peak density (64×64 empirical / expected 2D Gaussian) at 50k (5× med) / 200k / 400k atlas (5× med): 1.46 / 1.25 / 2.00 (0.10.1: 1.52 / 1.32 / 2.09); 3-size ladder (50k / 250k / 2M, 5× interleaved) 0/3 false unrolling. 14.3M-cell atlas (3 seeds): mean four-fold power 0.0572 (0.10.1: 0.0616), mean peak bin 50,395 (0.10.1: 52,039), `alpha_geo = 0.0` on all 3 seeds.

---

## 71-Dataset Benchmark — 0.10.1 vs 0.11.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H200)

MERIDIAN 0.10.1, MERIDIAN 0.11.0 (source commit `b6c09dd`; GPU path identical to `d3312d7`), and AnchorMap 0.2.0 (latest PyPI release) were evaluated interleaved across 3 seeds (0, 1, 2; 639 total fits, 0 errors; both 2,000×32 and 12,000×32 warmup fits per worker) on one NVIDIA H200 (150.1 GB) across AnchorMap's 71-dataset suite (N = 350 to 100,000, default calls `MERIDIAN(device="cuda", seed=seed)` and `AnchorMap(device="cuda", random_state=seed)`). Centroid Spearman averages over the exact 55 non-null datasets in AnchorMap's published 15-method pool.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.11.0 (s0)** | **3.8836 (#1)** | **4.1408** | **3.5405 (#1)** | **0.4859** | 0.4749 | **0.4770** | **0.9576** | **0.9615** | 0.7688 | 0.7362 | 0.8598 | 0.3372 | 0.1248 | 0.425 / 0.517 |
| *MERIDIAN 0.11.0 (3-seed)* | *3.9818 ± 0.0923* | *4.1561* | *3.7493* | *0.4870* | *0.4761* | *0.4777* | *0.9581* | *0.9614* | *0.7681* | *0.7344* | *0.8469* | *0.3397* | *0.1244* | *0.422 / 0.516* |
| MERIDIAN 0.10.1 (s0) | 3.8840 (#1) | 4.2148 | 3.4429 (#1) | 0.4859 | 0.4749 | 0.4766 | 0.9576 | 0.9615 | 0.7688 | **0.7365** | **0.8641** | 0.3384 | 0.1253 | 0.447 / 0.598 |
| *MERIDIAN 0.10.1 (3-seed)* | *3.9632 ± 0.0697* | *4.1596* | *3.7013* | *0.4871* | *0.4763* | *0.4776* | *0.9581* | *0.9614* | *0.7679* | *0.7345* | *0.8477* | *0.3399* | *0.1245* | *0.438 / 0.578* |
| AnchorMap 0.2.0 (H200 s0) | — | — | — | 0.4829 | **0.4766** | 0.4736 | 0.9573 | 0.9609 | **0.7709** | 0.7217 | 0.8376 | **0.3449** | **0.1283** | **0.313 / 0.453** |
| *AnchorMap 0.2.0 (H200 3-seed)* | — | — | — | *0.4829* | *0.4765* | *0.4736* | *0.9574* | *0.9606* | *0.7701* | *0.7209* | *0.8364* | *0.3448* | *0.1278* | *0.276 / 0.359* |
| AnchorMap 0.2.0 (pub., s0) | 4.2549 (#2) | 4.3204 | 4.1674 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.2794 (#3) | 6.1496 | 4.1191 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.7694 (#4) | 4.8768 | 6.9596 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3326 (#5) | **3.4472 (#1)** | 10.1799 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5557 (#6) | 6.4806 | 8.9892 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.11.0 remains first of 15 overall (3.8836 vs. AnchorMap 0.2.0's 4.2549) and leads AnchorMap on 6 of 7 ranking metrics by mean rank (`lcmc_raw`, `trust`, `cont`, `spearman`, `demap`, `centroid_spearman`; 50/71 wins on `spearman` at seed 0). Across all 71 datasets, 0.11.0 cuts mean wall time by **10.7%** vs. 0.10.1 (0.5775 ± 0.0191 s to 0.5156 ± 0.0032 s; median 0.4375 s to 0.4217 s; faster on 54/71 datasets by median, including `cifar10` 2.660 to 1.575 s and `llmh_agnews` 1.098 to 0.697 s; 4/71 strictly slower (`min(0.11.0) > max(0.10.1)`: `mfeatpix` +0.018 s, `texture` +0.014 s, `cardio` +0.014 s, `pbmc3k` +0.011 s); 7/71 slower on all 3 seed-matched runs; largest median slowdown `plants` +0.103 s). **Where AnchorMap 0.2.0 leads:** kNN@10 (0.4765 vs. 0.4761), K-means ARI (0.3448 vs. 0.3397), Silhouette (0.1278 vs. 0.1244), and warm <100k wall time (median 0.276 s vs. 0.422 s; seeds 1–2 without first-seed JIT: 0.258 / 0.256 s) and mean VRAM (0.437 vs. 0.694 GB).

- **Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.11.0 DEMaP 0.9937 and LCMC@10 0.8576 in 0.465 s (0.10.1: 0.9931 / 0.8514 in 0.490 s; AnchorMap 0.2.0: 0.3889 / 0.7849 in 0.314 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.11.0).*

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

- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), centroid Spearman moves from 0.968 (0.10.1, coiled) to 0.861 (0.11.0, unrolled): the unrolled sheets bend into two lobes and each small neighboring group (`G3`, `G4`, `G5`) sits inside its sheet's bay instead of beside it, shifting centroid distances while keeping who neighbors whom. Across the 12 labeled datasets in the independent open suite, companion mean centroid Spearman moves from 0.8675 to 0.8577 (nested rings 1.000 to 1.000, two rolls + blobs 0.964 to 0.914, three parallel shells 0.968 to 0.861).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **Heavily noisy Swiss roll (`noise1.0`):** In the extended unrolling battery, `noise1.0` moves from 0.6599 / 0.6442 / 0.2618 (0.10.1, half-unrolled on seeds 0–1 at alpha 0.3989 / 0.3804) to 0.2797 / 0.3117 / 0.2588 (0.11.0, alpha 0.0 on all 3 seeds). Because thickness now includes point-level within-patch SVD, noise that centroid averaging previously hid raises `e_thick` from 0.1623 to 0.2714 (`e_thick_x = 0.4788`, `e_thick_c = 0.1538`) on seed 0, pushing `e_chart + e_edge + e_thick` from 0.4978 above `e_bend = 0.5929` to 0.6077 (on seed 1, both `e_thick` 0.1711 → 0.2842 with `e_thick_x = 0.4718`, `e_thick_c = 0.1712` and a bridge lowering `e_bend` 0.6057 → 0.4878 decide; seed 2 is alpha 0.0 in both).
- **Small recall dip where unrolling fires (`swiss_roll_15k`):** Across 5 interleaved warm repeats, median Recall@15 moves slightly from 0.8702 to 0.8691 (Global Sp 0.3866 to 0.3862, while warm time improves 0.405 s to 0.395 s).
- **Small residual runtime overhead on a few low-dimensional sets and temporary Gram VRAM:** On datasets where unrolling does not fire (`alpha_geo = 0`), outputs are bit-identical to 0.10.1 on single-thread CPU (`max_abs_diff = 0.0`) and 0.11.0 is 10.7% faster overall across the 71-dataset suite (54/71 faster by median). Five datasets with tight repeat spread remain slightly slower from within-patch splitting (`fmnist_70k` +0.043 s, `hier_tree_30k` +0.039 s, `mnist_70k` +0.032 s, `hierarchy` +0.048 s, `letter` +0.031 s where `e_thick = 0.6165 < e_bend = 0.6323` enters GPU SMACOF), while `heart_60k` (−0.101 s), `hydra_22k` (−0.059 s), `immune_33k` (−0.037 s), `swiss_roll_15k` (−0.010 s), `mammoth` (−0.001 s), `1.3M` mouse brain (−0.013 s), and all six wide datasets (`mnist` −0.118 s, `fmnist` −0.019 s, `kmnist` −0.002 s, `dino_cifar100` −0.051 s, `clip_cifar10` −0.071 s, `llm_dbpedia` −0.208 s; `cifar10` −1.084 s in the 71-dataset run) are faster. On 4-thread CPU, geodesic patch splitting still adds compute over 0.10.1 (`roll_60k_x_100`: 0.050 → 0.184 s; `roll_40k_x_200`: 0.051 → 0.279 s; faster than un-batched `dcf88bf` at 0.210 / 0.322 s because CPU keeps covariance patches on BLAS `pc.T @ pc`). The compiled union-find (`_uf_roots`) has a one-time cold compile of 608.9 ms per install (146.2 ms disk-cache load per new process, 0.0065 ms warm call). On `mnist` (70k × 784) seed 1 of the 71-dataset run, peak VRAM reached 4.85 GB (vs. 2.67 GB in 0.10.1) due to the temporary `free_vram // 8`-budgeted `float64` covariance/Gram buffer (mean VRAM 0.694 vs. 0.684 GB; shrinks automatically on smaller GPUs).
- **Megascale projection pile-ups remain for 0.12.0:** 0.11.0 keeps 0.10.1's exact global-Z repulsion, `grid_size = 512`, and `c_tail = 0.010` (14.3M-cell atlas 3-seed mean peak bin 50,395 vs. 52,039; 128.9M and 119.8M atlases were not re-run on 0.11.0 — 0.10.1 peak bins were 138,078 and 85,841, expected unchanged because megascale code is identical and `alpha_geo = 0.0` on all three 14.3M seeds). Fixing projection-stage pile-ups (`project_atlas` / `ood.py`) is the 0.12.0 target.

- **Wide and megascale projection overhead:** First-order dual k×k Moving Least Squares adds per-query neighbor gathers and solves during `project_atlas`. On H100, 10M × 50 takes 13.58 s (vs 10.69 s in 0.8.0), 1M × 50 takes 4.73 s (vs 3.98 s; R15 0.0424 vs 0.0575; peak VRAM 6.87 GB vs 6.47 GB), and uniform random sparse CSR 300k × 2,000 takes 58.23 s (vs 12.28 s; 4.16 GB VRAM).
- **Imbalanced 20k × 32 benchmark:** Atlas global Spearman is slightly lower than 0.8.0 (0.844 vs 0.852 at 2k; 0.846 vs 0.847 at 5k), and direct-fit global Spearman also fell (0.856 vs 0.881). At 5k, rare-niche R15 (0.889 vs 0.864) and area-per-cell CV (0.349 vs 0.365) improved; overall R15 is slightly lower (0.111 vs 0.124 at 2k; 0.135 vs 0.143 at 5k) and 2k area-per-cell CV is higher (0.481 vs 0.403).
- **Centroid Spearman dip on the 71-dataset suite:** Centroid Spearman dropped on 30 datasets vs rising on 14 (mean 0.8577 vs 0.8642), including drops on `llm_emotion` (−0.168), `cnae9` (−0.163), and `micromass` (lower on all metrics). K-means ARI (0.3357) and Silhouette (0.1233) remain near 0.8.0 (0.3382 / 0.1243) and AnchorMap (0.3433 / 0.1289).
- **Warm GPU latency and memory vs. AnchorMap on <100k sets:** Across the 71-dataset suite on one NVIDIA H200 (3 seeds interleaved), MERIDIAN 0.11.0 averages 0.516 s (median 0.422 s, 10.7% faster than 0.10.1's 0.578 s), while AnchorMap 0.2.0 averages 0.359 s (median 0.276 s; 0.258 / 0.256 s on seeds 1–2 after first-seed JIT) and uses less mean VRAM (0.437 vs. 0.694 GB). AnchorMap also leads 3-seed mean kNN@10 (0.4765 vs. 0.4761), K-means ARI (0.3448 vs. 0.3397), and Silhouette (0.1278 vs. 0.1244).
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

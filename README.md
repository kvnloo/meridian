# MERIDIAN (meridian-embed 0.19.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files, cosine/correlation/precomputed distances, zero-drift `transform()`, and online `partial_fit()` from a few thousand rows to 14M-cell atlases.

![MERIDIAN 0.19.0 every-row transform() neighbor recall across atlases and 91 open datasets](docs/meridian-new-cells.png)

*Held-out 15-NN recall of `transform()` on 50,000 unseen cells across five large atlases and 91 open datasets (NVIDIA H100). Searching every fitted row raises 14.2M-cell recall 3.90× (0.069 → 0.271) and human immune recall 2.52× (0.048 → 0.121), matching or exceeding fitted-cell neighbor recall (new cells sit closer to fitted neighbors than fitted cells sit to each other; see Trade-Offs below).*

![MERIDIAN 0.18.0 full-row CUDA megascale comparison](docs/meridian-v018-real-maps.png)

*Full-row CUDA maps (introduced in 0.18.0, preserved in 0.19.0) vs. 0.17.0 landmark atlases across 585k lung, 1.26M immune, 1.3M mouse brain, and 14.3M 607-species (50-D panel: 0.152 → 0.305 recall; 307-D H100 table below: 0.1310 → 0.2643).*

## Highlights in 0.19.0

- **Every-row `transform()` and frozen `partial_fit()`:** Full-row CUDA maps now store and probe every fitted row via an inverted-list index (`ListSearch`) instead of 200k sampled landmarks, placing new cells with a local power-4 kernel (`place_among`) and local map radii (`map_radius2`).
- **Up to 3.90× higher held-out `transform()` recall (atomic H100 vs. 0.18.0):**
  - 607-species 14.2M (50-D): Recall@15 0.0695 → **0.2711** (**3.90×**), Recall@15-in-50 0.1719 → **0.4196**.
  - Human immune 1.21M (3 seeds): Recall@15 0.0481 → **0.1210** (**2.52×**), VRAM 0.97 → **0.68 GB**.
  - Mouse brain 1.26M (3 seeds): Recall@15 0.1153 → **0.1997** (**1.73×**), VRAM 0.96 → **0.70 GB**.
  - Human lung 535k (3 seeds) & 1.45M 607-species: Recall@15 0.1929 → **0.2524** and 0.2651 → **0.3618** (**1.36×**).
  - 91 open datasets (71 suite + 20 open): mean held-out Recall@15 0.4666 → **0.4918** (**68/91** improved), Trust@15 0.9067 → **0.9094**, Cont@15 0.9165 → **0.9184**.
- **Near-exact fitted-row round-trip & frozen-map growth:** Re-transforming fitted rows lands on the exact fitted coordinate for **99.9–100%** of rows (99.978% across all 14.22M rows due to approximate inverted-list probing; reference drift is 0.0).
- **Frozen `partial_fit` (+5.2 to +20.0 pp overall Recall@15):** Adding 20,000 cells to a frozen map rises from 0.0894 → **0.2897** (14.2M), 0.1750 → **0.2569** (1.26M brain), 0.1296 → **0.1833** (1.21M immune), and 0.2537 → **0.3058** (535k lung) with zero reference drift.
- **Hardened `transform_with_diagnostics()`, multi-outlier safety & high-D stability:**
  - `transform_with_diagnostics()` honors `chunk_size` (default 4,096), slashing 50,000-query lung diagnostics VRAM **5.3×** (11.50 → **2.18 GB**, zero OOM on 24 GB GPUs) with automatic CPU fallback on GPU OOM.
  - Zero-constant neighbor-median radius cap inside `place_among` cuts 6-outlier median error **2.5×** over 4,000 seeded draws (0.710 → **0.286** cluster widths, 0.4% far-group landings) and drops ±10%-perturbed far-group landings from **27.9% → 1.5%** at 6 far neighbors (9.3%→0.0% at 3; 22.0%→0.0% at 5).
  - Factored `float64` `map_radius2` eliminates high-D / large-span `+Inf` overflow, raising 32-D recall on digits (0.6712 → **0.6811**) and PBMC3k (0.3517 → **0.3647**).
- **Scoped streaming scale step:** Scoping the shrink-only `s*` scale step skips direct-start first capped updates while applying to full-row prior maps (and subsequent chained capped updates), trimming 3-seed `cap=5k` CPU 2.5k+47.5k wall time (**4.36 → 4.08 s**; KS 0.0437 → 0.0494 within spread 0.0110; `cap=10k` KS 0.0417 → 0.0366).
- **Full backward compatibility & 0.0 CPU `fit()` drift:** Pickled `v0.18.0` models load and run cleanly; CPU `fit()` is 6/6 bit-identical (`0.0` max diff) vs. `0.18.0`.

![MERIDIAN 0.18.0 continuous-group preservation across gaps](docs/meridian-v018-the-cut.png)

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)

## Every-Row `transform()` & Frozen `partial_fit()` Benchmark (0.18.0 vs. 0.19.0, NVIDIA H100)

| Atlas / Suite (Held-Out 50k Queries) | `transform()` R@15 (0.18.0 → 0.19.0) | Frozen `partial_fit` R@15 (all) | Frozen `new-among-new` R@15 | 1-Cell / 50k Latency (0.19.0) | Raw `.pkl` Size (0.18.0 → 0.19.0) |
|---|---:|---:|---:|---:|---:|
| **607 species, 14.2M** (50-D, 1s) | 0.0695 → **0.2711** (3.90×) | 0.0894 → **0.2897** | 0.4140 → 0.4088 | 5.47 ms / 0.94 s | 0.31 → 6.43 GB |
| **607 species, 1.45M** (50-D, 1s) | 0.2651 → **0.3618** (1.36×) | 0.3015 → **0.4032** | 0.4096 → 0.4027 | 5.26 ms / 0.40 s | 0.21 → 0.66 GB |
| **Mouse brain, 1.26M** (3s) | 0.1153 → **0.1997** (1.73×) | 0.1750 → **0.2569** | 0.1906 → 0.1758 | 9.08 ms / 0.37 s | 0.24 → 0.57 GB |
| **Human immune, 1.21M** (3s) | 0.0481 → **0.1210** (2.52×) | 0.1296 → **0.1833** | 0.0930 → 0.0787 | 4.97 ms / 0.37 s | 0.25 → 0.55 GB |
| **Human lung, 535k** (3s) | 0.1929 → **0.2524** (1.31×) | 0.2537 → **0.3058** | 0.2773 → 0.2690 | 6.04 ms / 0.18 s | 0.20 → 0.16 GB |
| **91 open datasets** (mean) | 0.4666 → **0.4918** (68/91 up) | — | — | R@50 0.6368 → **0.6565** | Label 0.8032 → **0.8062** |

## Direct-Path Benchmark: 0.18.0 vs 0.19.0 (NVIDIA H100, 5 Interleaved Repeats)

| Dataset | Time 0.18.0 (s) | Time 0.19.0 (s) | VRAM 0.18.0 (MiB) | VRAM 0.19.0 (MiB) | Recall@15 0.18.0 | Recall@15 0.19.0 | Purity@15 0.18.0 | Purity@15 0.19.0 | Global Sp 0.18.0 | Global Sp 0.19.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 0.981 ± 0.026 | 0.963 ± 0.001 | 834.7 | 834.7 | 0.3854 | 0.3856 | 0.9528 | 0.9527 | 0.6526 | 0.6521 |
| Fashion-MNIST 70K | 0.964 ± 0.000 | 0.963 ± 0.008 | 839.1 | 839.1 | 0.3994 | 0.3993 | 0.7859 | 0.7861 | 0.8866 | 0.8862 |
| Heart 60K | 0.925 ± 0.030 | 0.929 ± 0.013 | 794.2 | 794.2 | 0.3439 | 0.3446 | 0.7247 | 0.7262 | 0.7986 | 0.7987 |
| Immune 33K | 1.009 ± 0.013 | 1.010 ± 0.014 | 604.8 | 604.8 | 0.2836 | 0.2831 | 0.9398 | 0.9402 | 0.9515 | 0.9515 |
| Hierarchical Tree 30K | 0.749 ± 0.012 | 0.750 ± 0.015 | 475.3 | 475.3 | 0.1668 | 0.1659 | 1.0000 | 1.0000 | 0.9775 | 0.9776 |
| Hydra 22K | 0.819 ± 0.012 | 0.825 ± 0.003 | 420.1 | 420.1 | 0.4078 | 0.4090 | 0.8739 | 0.8741 | 0.9266 | 0.9267 |
| Mammoth | 0.386 ± 0.012 | 0.381 ± 0.015 | 230.8 | 230.8 | 0.8080 | 0.8079 | 0.9632 | 0.9620 | 0.9816 | 0.9816 |
| Swiss Roll 15K | 0.472 ± 0.029 | 0.462 ± 0.020 | 367.5 | 367.5 | 0.8872 | 0.8875 | 0.9588 | 0.9584 | 0.3863 | 0.3863 |

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in 0.18.0 and 49/50 in 0.19.0 (0 false triggers on controls).

## Megascale Full-Row CUDA Atlases: 0.18.0 vs 0.19.0 (NVIDIA H100)

| Atlas (Full-Row CUDA) | Recall@15 (0.18.0 → 0.19.0) | Trust / Purity | Global Sp (0.18.0 → 0.19.0) | Crowding / Cuts | Wall (s) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **14.27M × 307 607-Species** (3s, med) | 0.2638 → **0.2639** | T3k 0.9160 | 0.4737 → 0.4697 | mx2k 6710, rim 3 | 190.4 | 35008 |
| **1.3M Mouse Brain** (5s) | 0.2125 → **0.2121** | T15 0.9629, C15 0.9514 | 0.9250 → **0.9258** | mx2k 101, p99 28 | 9.11 | 2301 |
| **1.26M Human Immune** (2s) | 0.1238 → **0.1242** | P15 0.9758 | 0.9053 → **0.9052** | NK 0.0063, torn 0.0193 | 12.16 | 2679 |
| **585k Human Lung** (2s) | 0.2715 → 0.2690 | P15 0.9627 | 0.6629 → 0.6625 | torn 0.0498 | 4.35 | 1204 |
| **48 Disconnected Sheets** (600k, 2s) | **48 / 48** whole | mean R² **0.9992** | — | — | 4.19 | — |

## Independent 21-Dataset Open Benchmark (0.18.0 vs. 0.19.0)

Five interleaved repeats on the frozen 21-dataset open harness (11 real + 10 curved, NVIDIA H100):

| Version (5 Repeats, H100) | Recall@15 | Trust@15 | Cont@15 | Global Sp | Unroll Sp (6) | Wall (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.18.0 | 0.6132 | 0.9799 | 0.9744 | 0.7923 | 0.9947 | 151.6 | 2301.1 |
| **MERIDIAN 0.19.0** | **0.6135** | **0.9799** | **0.9744** | **0.7921** | **0.9947** | 151.0 | 2301.1 |

All five null classes pass with **0 false calls**: depth nulls (0/4), row/column shuffle stability (Zeisel 5-shuffle Sp 0.9708, CPU/GPU Sp 0.9809), 5-seed unroll flip share (0/20 datasets), bidirectional role-swap reference drift (0.0 across Jurkat and all five atlases), and structureless Gaussian/disc/Gamma controls up to 2M rows (0 false unrolls).

![MERIDIAN 0.17.0 streaming and composition-shift benchmark plate](docs/meridian-v017-streaming.png)

### Independent Blind Held-Out Evaluation (0.18.0 Completed; No New 0.19.0 Claim)

An independent blind benchmark on strictly unseen datasets evaluated **MERIDIAN 0.18.0** (not yet re-run on `0.19.0`):

- **Gen-2 Real final slot (18 unseen real datasets):** `0.18.0` improved all 9/9 metrics over `0.17.0` (`recall15` 0.2874 #1/9, `trust15` 0.9560 #1/9, `global_spearman` 0.8390 #1/9, `demap` 0.7767 #1/9, `centroid_spearman` 0.7654 #1/9, `kmeans_ari` 0.2696) with 17.6% lower peak VRAM and 0/88 false unrolls.
- **Gen-3 Real fresh baseline (20 strictly unseen real datasets incl. 8 megascale >200k vs. 7 incumbents):** `0.18.0` ranked strict 95%-CI #1 on `recall15` (0.3508 vs. openTSNE 0.3242), `global_spearman` (0.8691 vs. AnchorMap 0.8419), and `demap` (0.8192 vs. AnchorMap 0.7986), #1 on `centroid_spearman` (0.8092), and **2.15 s** median wall (5.0× faster than AnchorMap, 22–60× faster than PHATE/PaCMAP/TriMap/UMAP/openTSNE).
- **Gen-3 Curved (14 unseen curved manifolds):** 10/10 unrollable, 0/4 false unrolls, median `unroll_spearman` 0.9956, `chart_spearman` 0.9783.

## 71-Dataset Benchmark — 0.18.0 vs 0.19.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.19.0 (s0)** | **3.6151 (#1)** | 3.7500 | 3.4353 | 0.4859 | 0.4794 | 0.4812 | 0.9601 | 0.9621 | 0.7649 | 0.7389 | 0.8553 | 0.3441 | 0.1332 | 0.262 / 0.409 |
| **MERIDIAN 0.19.0 (3-seed)** | **3.6198 ± 0.0221 (#1)** | 3.7324 | 3.4698 | 0.4860 | 0.4795 | 0.4811 | 0.9604 | 0.9621 | 0.7643 | 0.7378 | 0.8541 | 0.3442 | 0.1326 | 0.262 / 0.408 |
| MERIDIAN 0.18.0 (s0) | **3.6165 (#1)** | 3.7465 | 3.4433 | 0.4857 | 0.4792 | 0.4811 | 0.9603 | 0.9620 | 0.7651 | 0.7391 | 0.8563 | 0.3451 | 0.1340 | 0.268 / 0.425 |
| MERIDIAN 0.18.0 (3-seed) | **3.6178 ± 0.0154 (#1)** | 3.7289 | 3.4698 | 0.4859 | 0.4794 | 0.4811 | 0.9605 | 0.9622 | 0.7644 | 0.7381 | 0.8541 | 0.3430 | 0.1327 | 0.266 / 0.415 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4830 | 0.4769 | 0.4736 | 0.9575 | 0.9607 | **0.7699** | 0.7215 | 0.8473 | 0.3487 | 0.1280 | 0.281 / **0.311** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4828 | 0.4767 | 0.4735 | 0.9574 | 0.9608 | 0.7706 | 0.7216 | 0.8420 | 0.3450 | 0.1278 | 0.279 / 0.309 |
| AnchorMap 0.2.0 (pub., s0) | 4.3031 (#2) | 4.4225 | 4.1440 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3464 (#3) | 6.2236 | 4.1768 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8191 (#4) | 4.9613 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3809 (#5) | **3.5282 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4982 | 9.0047 | — | — | — | — | — | — | — | — | — | — | — |

Mean GPU VRAM across all 71 datasets stays **0.352 GiB** (0.377 GB decimal), and single-fit maximum VRAM stays **2.216 GB** on CIFAR-10 (exact match to 0.18.0).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

## Honest Trade-Offs and Limitations

- **Saved model size:** Storing every fitted row grows uncompressed `pickle.dump` size on large maps (0.20 → 0.16 GB at 535k, 0.24 → 0.57 GB at 1.26M, 0.31 → 6.43 GB at 14.2M).
- **Batch `transform()` latency & VRAM:** Single-cell queries speed up 1.9–2.6× (10–24 ms → 5.0–9.1 ms), while single 1,000-cell calls take **3.1–17.7× longer** (13–19 → 57–229 ms) and 50,000-cell batches take **4.3–17.7× longer** (0.04–0.05 → 0.18–0.94 s; 4.46 GB VRAM at 14.2M). Low GPU memory falls back to CPU with a `RuntimeWarning`.
- **New-on-fitted overlap:** Power-4 placement places more queries within `0.1 × d_nn` of a fitted cell on dense atlases (immune 0.232 → 0.521, brain 0.373 → 0.473, 14.2M 0.832 → 0.933) and Gaussian/disc nulls (0.02–0.11 → 0.36–0.87), while MNIST drops 5.0× (0.194 → 0.039).
- **Frozen-batch `new-among-new` recall:** In frozen `partial_fit`, overall Recall@15 rises +5.2 to +20.0 pp across all five atlases, while `new-among-new` recall dips slightly (immune 0.093 → 0.079, brain 0.191 → 0.176, lung 0.277 → 0.269, 14.2M 0.414 → 0.409).
- **Every-row scope & diagnostic edge behaviors:** Every-row `transform()` applies to full-row CUDA fits (`fit_route_["rows"] == "all"`); CPU fits and maps that cross `atlas_size` via `partial_fit()` keep landmark references. `jacobian_norm` vanishes near exact fitted rows and can spike on 0.02–0.16% of near-tied queries; axis-aligned `map_radius2` shows 3–5% rotation sensitivity.
- **Full-row CUDA route behaviors (from 0.18.0):** On `N > atlas_size` full-row CUDA fits, `early_exag` and `init_radius` are inactive, map RMS radius scales with `sqrt(N)` above `atlas_size` (21 → 403 across 50k → 50,001), extreme far rows (1,000 of 250k at 100×) compress the main map into 1.4–2.4% of canvas cells, and 3,000 of 1M at 10,000× takes 199 s vs. 69 s on L4.
- **Capped-streaming rim contraction:** On GPU `all_rows -> partial_fit` updates (`47.5k+2.5k` / `25k+25k`), added Gaussian points sit slightly closer inside the 99% rim (0.19–0.32% vs. ideal 1.0%); on 3-D `47.5k+2.5k` updates, 3.4–3.8% sit past the rim.
- **Open non-derived constants (`9`):** MERIDIAN has zero dataset-specific tuning knobs, and retains **9** open non-derived fixed constants audited in [docs/design-constants.md](docs/design-constants.md) (2 direct-path + 5 full-row CUDA + 2 `place_among` constants: `power = 4.0`, `kernel_width = 1.0`).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)

## Quick Start

```bash
# CPU or PyTorch fallback
pip install meridian-embed

# Recommended on NVIDIA GPUs (enables native CUDA kernels & full speed/VRAM scaling)
pip install "meridian-embed[cuda]"
```

```python
from meridian import MERIDIAN, embed_anndata

# Dense array, sparse CSR matrix (including N > atlas_size), or cosine/correlation/precomputed
model = MERIDIAN()
Y = model.fit_transform(X)

# Zero-drift inductive projection + calibrated OOD novelty diagnostics
res = model.transform_with_diagnostics(X_new)
Y_new, novelty = res["Y"], res["novelty"]
model.partial_fit(X_more)
Y_all = model.embedding_

# Drop-in AnnData helper (zero hard scanpy/anndata dependency)
embed_anndata(adata, use_rep="X_pca")
```

## License

MIT License. Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

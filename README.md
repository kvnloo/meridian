# MERIDIAN (meridian-embed 0.20.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files, cosine/correlation/precomputed distances, zero-drift `transform()`, and online `partial_fit()` from a few thousand rows to 14M-cell atlases.

![MERIDIAN 0.20.0 exact CUDA list-search speedup across large atlases and wide features](docs/meridian-v020-transform-speed.png)

*Warm `transform()` latency on NVIDIA L4 across four large atlases (1,000 queries) and six wide-feature / heavy-tie benchmarks (0.19.0 vs. 0.20.0). Exact CUDA list-search speeds up 1,000-query batches **19.7×–70.7×** while eliminating all 3,657 fitted-row round-trip misses at 14.2M cells (100.000% exact) and lowering 50k peak VRAM 6–28%.*

![MERIDIAN 0.19.0 every-row transform() neighbor recall across atlases and 91 open datasets](docs/meridian-new-cells.png)

*Held-out 15-NN recall of `transform()` on 50,000 unseen cells (introduced in 0.19.0, preserved in 0.20.0; NVIDIA H100). Searching every fitted row reaches 0.2718 recall at 14.2M cells and 0.4918 mean recall across 91 open datasets.*

![MERIDIAN 0.18.0 full-row CUDA megascale comparison](docs/meridian-v018-real-maps.png)

*Full-row CUDA maps (introduced in 0.18.0, preserved in 0.20.0) vs. 0.17.0 landmark atlases across 585k lung, 1.26M immune, 1.3M mouse brain, and 14.3M 607-species (50-D panel: 0.152 → 0.305 recall; 307-D H100 table below compares 0.19.0 vs. 0.20.0: 0.2634 → 0.2634).*

## Highlights in 0.20.0

- **19.7×–70.7× faster exact CUDA `transform()` on large atlases (`_list_search.py`, `_graph_cuda.py`):** Replaced Python list-gather search with fused 64-bit exact CUDA paged & matrix list-search kernels that match binary64 Euclidean and cosine neighbor IDs with zero TF32 rounding.
  - **NVIDIA L4 (warm 1,000-query latency, paired same map):** 14.2M 607-species 1,220.7 → **17.3 ms** (**70.7×**), 1.21M immune (cosine) 349.6 → **7.9 ms** (**44.1×**), 1.26M mouse brain 368.8 → **9.5 ms** (**38.7×**), 535k lung 123.3 → **6.3 ms** (**19.7×**).
  - **NVIDIA H100 (warm 1,000-query latency):** 14.2M 230.9 → **8.4 ms** (**27.4×**), 1.45M 61.8 → **7.2 ms** (**8.6×**), 1.26M brain 56.7 → **6.2 ms** (**9.2×**), 1.21M immune 59.5 → **7.5 ms** (**7.9×**), 535k lung 89.8 → **5.8 ms** (**15.4×**).
  - **50,000-cell batches & 20k far-outlier queries (L4):** 50k batches speed up **2.4×–4.6×** (14.2M 1,449.8 → **317.2 ms**, brain 472.5 → **108.7 ms**, immune 312.4 → **123.6 ms**, lung 163.7 → **67.6 ms**) with **6–28% lower VRAM**; 20k 1,000× far-outlier queries speed up **5.7×–8.7×** (brain 28.85 → **3.31 s**, lung 9.97 → **1.27 s**, immune 0.285 → **0.050 s**).
- **100.000% exact 14.22M fitted-row round-trip (`3,657 → 0` misses):** Probing all 14,223,214 fitted cells on 607-species 50-D drops round-trip misses from 3,657 (max error 6.95, 138.4 s) to **0 / 14,223,214** (0.0 max error, **79.5 s** on L4), fixes 2 wrong 0.19.0 neighbors among 50k held-out Lung queries (`max_y_diff` 3.30) to match binary64, and shifts 14.2M shared-map queries up to 2.71 units.
- **Wide-feature Euclidean speedup & GPU normalization:** Width-scaled dispatch (`lin256_x2`) and cached norms drive the 200-query gain on 2,000-gene lung, while GPU Euclidean query normalization (`transfer_euclidean`) is the main driver at 500–1,500 queries (offsetting a slower underlying search step at large 2,000-D batches), speeding up all **13/13** dense & CSR lung Euclidean batches (**1.08×–2.15×**) and binary 24-D ties (**3.68×**).
- **Hardening fixes (all 4 verified on real NVIDIA L4 GPU; 2 unit tests mock memory readings):**
  - Log-space `math.lgamma` in `map_radius2` prevents `OverflowError` at `n_components >= 342` (verified up to 512-D online calls and 2,048-D `map_radius2`).
  - Non-sticky GPU recovery in `_query_device()` automatically returns to CUDA once VRAM frees up after a transient CPU fallback, and sizes query VRAM by the streamed chunk (keeping 6M × 1,000 streamed batches on GPU).
  - Replaced legacy `allow_tf32` in `ood.py` with modern `fp32_precision` handling so public `transform()` and `transform_with_diagnostics()` succeed when `torch.backends.cuda.matmul.fp32_precision = "tf32"`.
- **Zero CPU drift & full backward compatibility:** CPU `fit()` and `transform()` are **6/6 exact 0.0 bit-identical** vs. `0.19.0`, and pickled `0.19.0` models load with exact `0.0` diff.

![MERIDIAN 0.18.0 continuous-group preservation across gaps](docs/meridian-v018-the-cut.png)

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)

## Exact CUDA `transform()` Speed & Round-Trip Benchmark (0.19.0 vs. 0.20.0, NVIDIA L4)

| Atlas (Paired Same Map, NVIDIA L4) | 1k Queries (0.19.0 → 0.20.0) | 10k Queries (0.19.0 → 0.20.0) | 50k Queries (0.19.0 → 0.20.0) | 50k VRAM (GiB) | 20k 1,000× Far (s) | Fitted Round-Trip Misses |
|---|---:|---:|---:|---:|---:|---:|
| **607 species, 14.2M** (50-D) | 1,220.7 → **17.3 ms** (70.7×) | 1,257.4 → **62.8 ms** | 1,449.8 → **317.2 ms** | 3.63 → **3.41** | — | 3,657 → **0** (138.4 → **79.5 s**) |
| **Mouse brain, 1.26M** (50-D) | 368.8 → **9.5 ms** (38.7×) | 387.9 → **25.1 ms** | 472.5 → **108.7 ms** | 0.69 → **0.58** | 28.85 → **3.31** | 0 → **0** (5.24 → **2.93 s**) |
| **Human immune, 1.21M** (50-D, cos) | 349.6 → **7.9 ms** (44.1×) | 265.5 → **23.3 ms** | 312.4 → **123.6 ms** | 0.67 → **0.57** | 0.285 → **0.050** | 0 → **0** (3.93 → **2.97 s**) |
| **Human lung, 535k** (30-D) | 123.3 → **6.3 ms** (19.7×) | 127.4 → **13.8 ms** | 163.7 → **67.6 ms** | 0.39 → **0.28** | 9.97 → **1.27** | 0 → **0** (1.36 → **0.76 s**) |

On NVIDIA H100 (atomic paired runs), held-out 50k `transform()` Recall@15 and frozen `partial_fit` stay level or rise across all five atlases and 91 open datasets (14.2M R@15 0.2708 → **0.2718**, 1k latency 230.9 → **8.4 ms**; 91 open sets R@15 0.4912 → **0.4918**).

## Direct-Path Benchmark: 0.19.0 vs 0.20.0 (NVIDIA H100, 5 Interleaved Repeats)

| Dataset | Time 0.19.0 (s) | Time 0.20.0 (s) | VRAM 0.19.0 (MiB) | VRAM 0.20.0 (MiB) | Recall@15 0.19.0 | Recall@15 0.20.0 | Purity@15 0.19.0 | Purity@15 0.20.0 | Global Sp 0.19.0 | Global Sp 0.20.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 1.196 ± 0.021 | 1.135 ± 0.021 | 834.7 | 834.7 | 0.3854 | 0.3853 | 0.9525 | 0.9529 | 0.6524 | 0.6522 |
| Fashion-MNIST 70K | 1.173 ± 0.005 | 1.131 ± 0.011 | 839.1 | 839.1 | 0.3987 | 0.3990 | 0.7859 | 0.7861 | 0.8862 | 0.8861 |
| Heart 60K | 1.147 ± 0.013 | 1.096 ± 0.013 | 794.2 | 794.2 | 0.3439 | 0.3434 | 0.7256 | 0.7253 | 0.7987 | 0.7987 |
| Immune 33K | 1.208 ± 0.008 | 1.126 ± 0.013 | 604.8 | 604.8 | 0.2833 | 0.2836 | 0.9399 | 0.9403 | 0.9515 | 0.9515 |
| Hierarchical Tree 30K | 0.991 ± 0.025 | 0.900 ± 0.005 | 475.3 | 475.3 | 0.1662 | 0.1667 | 1.0000 | 1.0000 | 0.9777 | 0.9778 |
| Hydra 22K | 1.035 ± 0.003 | 0.950 ± 0.018 | 420.1 | 420.1 | 0.4080 | 0.4080 | 0.8743 | 0.8739 | 0.9266 | 0.9266 |
| Mammoth | 0.383 ± 0.005 | 0.337 ± 0.018 | 230.8 | 230.8 | 0.8070 | 0.8078 | 0.9627 | 0.9618 | 0.9816 | 0.9816 |
| Swiss Roll 15K | 0.455 ± 0.003 | 0.410 ± 0.009 | 367.5 | 367.5 | 0.8873 | 0.8862 | 0.9587 | 0.9586 | 0.3863 | 0.3863 |

Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in 0.19.0 and 49/50 in 0.20.0 (0 false triggers on controls).

## Megascale Full-Row CUDA Atlases: 0.19.0 vs 0.20.0 (NVIDIA H100)

| Atlas (Full-Row CUDA) | Recall@15 (0.19.0 → 0.20.0) | Trust / Purity | Global Sp (0.19.0 → 0.20.0) | Crowding / Cuts | Wall (s) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| **14.27M × 307 607-Species** (3s, mean) | 0.2634 → **0.2634** | T3k 0.9172 | 0.4712 → 0.4696 | mx2k 6708, rim 3.0 | 194.3 | 35009 |
| **1.3M Mouse Brain** (5s, med) | 0.2115 → **0.2115** | T15 0.9630, C15 0.9514 | 0.9256 → **0.9259** | mx2k 104, p99 28 | 8.60 | 2301 |
| **1.26M Human Immune** (2s) | 0.1241 → **0.1242** | P15 0.9753 | 0.9042 → 0.9041 | NK 0.0023, torn 0.0133 | 10.75 | 2599 |
| **585k Human Lung** (2s) | 0.2710 → **0.2717** | P15 0.9625 | 0.6631 → 0.6625 | torn 0.0499 | 4.29 | 1204 |
| **48 Disconnected Sheets** (600k, 2s) | **48 / 48** whole | mean R² **0.9992** | — | — | 4.04 | — |

## Independent 21-Dataset Open Benchmark (0.19.0 vs. 0.20.0)

Five interleaved repeats on the frozen 21-dataset open harness (11 real + 10 curved, NVIDIA H100):

| Version (5 Repeats, H100) | Recall@15 | Trust@15 | Cont@15 | Global Sp | Unroll Sp (6) | Wall (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.19.0 | 0.6135 | 0.9800 | 0.9744 | 0.7923 | 0.9947 | 151.3 | 2301.1 |
| **MERIDIAN 0.20.0** | **0.6134** | **0.9799** | **0.9743** | **0.7923** | **0.9947** | 151.1 | 2301.1 |

All five null classes pass with **0 false calls**: depth nulls (0/4), row/column shuffle stability (Zeisel 5-shuffle Sp 0.9794, CPU/GPU Sp 0.9807), 5-seed unroll flip share (0/20 datasets), bidirectional role-swap reference drift (0.0 across Jurkat and all five atlases), and structureless Gaussian/disc/Gamma controls up to 2M rows (0 false unrolls).

![MERIDIAN 0.17.0 streaming and composition-shift benchmark plate](docs/meridian-v017-streaming.png)

### Independent Blind Held-Out Evaluation (0.19.0 Completed; No New 0.20.0 Claim)

An independent blind benchmark on strictly unseen datasets evaluated **MERIDIAN 0.19.0** (not yet re-run on `0.20.0`):

- **Gen-3 Real blind OOS `transform()` sweep (20 unseen real cohorts incl. 8 >200k):** `0.19.0` won **20W / 0T / 0L** on query-to-reference Recall@15 (0.2976 → **0.3347**, +3.71 pp, 95% CI [+3.01, +4.31] pp) with **31.0% lower VRAM** (542 → 374 MiB) and 0.0000 drift, at **1.21×** mean wall time (72.5 → 87.6 ms).
- **Gen-3 Real blind `fit()` parity on `0.19.0`:** Ranked #1 by mean on 5/9 metrics (3/9 strict #1 on `recall15`, `global_spearman`, `demap`; 5th first place on `kmeans_ari` within CI), with **13.3% lower mean `fit()` VRAM** across the 20 datasets (946.0 → 820.4 MiB) and **0/55** false unrolls (20 real datasets + 35 null checks).
- **Gen-3 Real blind caveats on `0.19.0`:** On high-D structureless 50-D Gaussian bidirectional nulls, power-4 density placement introduces exact coordinate collisions (1,705–1,797 of 50k queries to 5 dp; 6,060–6,283 of 250k) frozen `partial_fit()` trades within-query Recall@15 (-0.0052) for higher query-to-reference Recall@15 (+0.0091), and one cohort lowers mean `qry_centroid_spearman` (0.7947 → 0.7277; median 0.816 → 0.815).
- **Gen-3 Curved (14 unseen curved manifolds, `0.18.0`):** 10/10 unrollable, 0/4 false unrolls, median `unroll_spearman` 0.9956, `chart_spearman` 0.9783.

## 71-Dataset Benchmark — 0.19.0 vs 0.20.0 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.20.0 (s0)** | **3.5699 (#1)** | 3.7289 | 3.3578 | 0.4860 | 0.4795 | 0.4812 | 0.9600 | 0.9622 | 0.7652 | 0.7391 | 0.8590 | 0.3469 | 0.1337 | 0.264 / 0.412 |
| **MERIDIAN 0.20.0 (3-seed)** | **3.5946 ± 0.0262 (#1)** | 3.7300 | 3.4139 | 0.4860 | 0.4795 | 0.4811 | 0.9603 | 0.9622 | 0.7645 | 0.7381 | 0.8573 | 0.3451 | 0.1328 | 0.264 / 0.409 |
| MERIDIAN 0.19.0 (s0) | **3.5811 (#1)** | 3.7394 | 3.3700 | 0.4858 | 0.4792 | 0.4810 | 0.9601 | 0.9622 | 0.7651 | 0.7392 | 0.8588 | 0.3506 | 0.1338 | 0.261 / 0.421 |
| MERIDIAN 0.19.0 (3-seed) | **3.6188 ± 0.0347 (#1)** | 3.7429 | 3.4532 | 0.4859 | 0.4795 | 0.4812 | 0.9604 | 0.9621 | 0.7645 | 0.7379 | 0.8546 | 0.3450 | 0.1326 | 0.261 / 0.411 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4830 | 0.4769 | 0.4736 | 0.9575 | 0.9607 | **0.7699** | 0.7215 | 0.8473 | 0.3487 | 0.1280 | 0.281 / **0.311** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4828 | 0.4767 | 0.4735 | 0.9574 | 0.9608 | 0.7706 | 0.7216 | 0.8420 | 0.3450 | 0.1278 | 0.279 / 0.309 |
| AnchorMap 0.2.0 (pub., s0) | 4.3031 (#2) | 4.4225 | 4.1440 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3464 (#3) | 6.2236 | 4.1768 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8191 (#4) | 4.9613 | 6.9630 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3809 (#5) | **3.5282 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4982 | 9.0047 | — | — | — | — | — | — | — | — | — | — | — |

Mean GPU VRAM across all 71 datasets stays **0.352 GiB** (0.377 GB decimal), and single-fit maximum VRAM stays **2.216 GB** on CIFAR-10 (exact match to 0.19.0).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

## Honest Trade-Offs and Limitations

- **Warm single-row & cold-load NVRTC latency:** Warm single-row (`batch=1`) `transform()` is 0.88–0.90× as fast on L4 (4.2–6.2 → 4.7–7.0 ms, +0.5–0.8 ms launch overhead), and with `CUDA_CACHE_DISABLE=1` in fresh post-`load()` processes, first-call NVRTC compile adds **+1.1–1.4 s** on L4 (0.65–1.57 → 1.74–2.95 s; ~0.75 s with warm driver cache).
- **Minor H100 trade-offs:** 1.45M 1-row latency is 4.18 → 6.43 ms, Lung 100-row is 6.16 → 8.66 ms, and 14.2M 50k VRAM is 4.44 → 4.80 GB.
- **Wide-feature & ultra-wide trade-offs (L4):** The underlying list search is slower on large 2,000-D batches (hidden on dense Euclidean by GPU normalization; two small single-run wins — CSR 1k 1.08× and clust2000 1k 1.16× — sit near run-to-run noise).
- **Wide non-Euclidean & 5,000-D latency deltas (L4):** 2,000-D cosine clusters (+23.8% / +48.4%: 75.3–117.7 → 93.2–174.7 ms), 2,000-gene cosine 10k (+5.4%), 2,000-D correlation (+23–41%), and 5,000-D clusters (+51–74%). Low GPU VRAM falls back to CPU with a `RuntimeWarning`.
- **Saved model size & every-row placement trade-offs (from 0.19.0):** Retaining every fitted row grows uncompressed `pickle.dump` size on large maps (0.16 GB at 535k, 0.57 GB at 1.26M, 6.43 GB at 14.2M). Power-4 placement places more queries within `0.1 × d_nn` of a fitted cell on dense atlases and Gaussian nulls, and frozen `partial_fit` dips slightly on `new-among-new` recall while raising overall Recall@15 +5.2 to +20.0 pp.
- **Every-row scope & diagnostic edge behaviors:** Every-row `transform()` applies to full-row CUDA fits (`fit_route_["rows"] == "all"`); CPU fits and maps crossing `atlas_size` via `partial_fit()` keep landmark references. `jacobian_norm` vanishes near exact fitted rows and can spike on 0.02–0.16% of near-tied queries; axis-aligned `map_radius2` shows 3–5% rotation sensitivity.
- **Full-row CUDA route behaviors (from 0.18.0):** On `N > atlas_size` CUDA fits, `early_exag` and `init_radius` are inactive, map RMS radius scales with `sqrt(N)` above `atlas_size`, extreme far rows (1,000 of 250k at 100×) compress the main map into 1.4–2.4% of canvas cells, and 3,000 of 1M at 10,000× takes 199 s vs. 69 s on L4.
- **Capped-streaming rim contraction:** On GPU `all_rows -> partial_fit` updates (`47.5k+2.5k` / `25k+25k`), added Gaussian points sit slightly closer inside the 99% rim (means **0.20%** and **0.36%**, single runs 0.08–0.42%, vs. ideal 1.0%); on 3-D `47.5k+2.5k` updates, ~3.5% sit past the rim.
- **Open non-derived constants (`9`):** MERIDIAN has zero dataset-specific tuning knobs, and retains **9** open non-derived statistical constants plus a hardware-only layout-dispatch threshold (`0` effect on mathematical output) audited in [docs/design-constants.md](docs/design-constants.md).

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

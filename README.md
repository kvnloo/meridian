# MERIDIAN (meridian-embed 0.16.1)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants; fixed dimensionless constants and sweeps are listed in [`docs/design-constants.md`](docs/design-constants.md).

> Above `atlas_size` (default 200,000), it switches to streaming landmark-atlas projection with frozen Sinkhorn balancing and all-row 512-point chart refinement.

> Both `fit()` and joint `partial_fit(freeze_reference=False)` share the whole-patch population objective; only `metric="precomputed"` and opt-in `compression > 0` use the legacy 64-anchor path. Geodesic unrolling runs for `n_components == 2` only (with selective parent splitting when `alpha_geo > 0`), and CPU fits use IVF k-NN when `len(centroids) > n_probe`.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (see the 0.16.1 tables below for current timings, VRAM, and accuracy). Panel D grey line is a pre-release build before anchoring the CUDA-graph pool, not 0.8.0.*

---

## Highlights in 0.16.1

MERIDIAN 0.16.1 replaces fixed megascale Sinkhorn damping with a zero-constant empirical-Bayes rule, cuts 2M 50-D Gaussian radial KS by 2.15× (0.0609 to 0.0283), fixes float32 exact-hit cancellation on atlas anchors (64.5% to 99.99%), speeds up frozen CPU `partial_fit` by up to 10.9×, and leaves CPU `fit()` bit-identical for N ≤ 200,000.

- **Zero-constant empirical-Bayes Sinkhorn damping (`_atlas.py`, `ood.py`, `meridian.py`):** Replaces fixed damping 0.5 with `gamma* = CV_0 / (1 + CV_0)` from unweighted atlas occupancy overdispersion (persisted in `save()`/`load()` with a 0.5 fallback for pre-0.16.1 checkpoints), cutting 400k/2M Gaussian KS (0.0365 to 0.0317 and 0.0609 to 0.0283) and 400k Gamma(0.5) KS (0.0978 to 0.0934).
- **Exact self-match float32 cancellation guard (`ood.py`):** Zeroes `d[:, 0]` before OOD scoring and affinity calibration whenever query coordinates match `X_ref[idx[:, 0]]` bit-for-bit, raising 400k atlas anchor self-hits from 64.5% to 99.99% at zero runtime overhead.
- **Faster frozen CPU `partial_fit` (`_incremental.py`):** Aligns default CPU grid size to 256 for N ≤ 16,384 (matching `fit()`, ~3× speedup) and precomputes static `Y_ref` 2-D FFT repulsion grids once via exact linear superposition (~3–4× further speedup, ref_drift = 0.0), cutting CPU-1T frozen `partial_fit` 10.9× on 1k+300 (6.719 to 0.616 s) and 2.4× on 10k+2k (4.43 to 1.85 s).
- **Constant-row correlation fix (`_metrics.py`, `meridian.py`):** Preserves merged community PR #17 zeroing constant-variance rows cleanly before unit-normalization under `metric="correlation"` (zero change to Euclidean or cosine fits).
- **Remaining non-derived constants (3, down from 4 in 0.16.0):** `_incremental.py:759-760`, `meridian.py:344,346,429`, and `geodesic.py:500`; Sinkhorn damping (`ood.py:343`) is now derived directly from the atlas graph.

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

## Direct-Path Benchmark: 0.16.0 vs 0.16.1 (NVIDIA H100, 5 Interleaved Repeats)

Measured with default `MERIDIAN(device="cuda", seed=rep)` in one session via persistent pipe workers running strictly interleaved repeats against live 0.16.0 (`31be0982`; 1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.16.0 (s) | Time 0.16.1 (s) | VRAM 0.16.0 (MiB) | VRAM 0.16.1 (MiB) | Recall@15 0.16.0 | Recall@15 0.16.1 | Purity@15 0.16.0 | Purity@15 0.16.1 | Global Sp 0.16.0 | Global Sp 0.16.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 0.930 (IQR 0.025) | 0.898 (IQR 0.012) | 903 | 903 | 0.3879 | 0.3880 | 0.9538 | 0.9535 | 0.6529 | 0.6524 |
| Fashion-MNIST 70K | 0.898 (IQR 0.016) | 0.929 (IQR 0.012) | 906 | 906 | 0.3992 | 0.3984 | 0.7869 | 0.7856 | 0.8862 | 0.8863 |
| Heart 60K | 0.837 (IQR 0.027) | 0.906 (IQR 0.091) | 852 | 852 | 0.3450 | 0.3439 | 0.7262 | 0.7256 | 0.7986 | 0.7986 |
| Immune 33K | 0.955 (IQR 0.106) | 1.015 (IQR 0.127) | 638 | 638 | 0.2847 | 0.2840 | 0.9401 | 0.9403 | 0.9510 | 0.9511 |
| Hierarchical Tree 30K | 0.652 (IQR 0.107) | 0.717 (IQR 0.014) | 505 | 505 | 0.1661 | 0.1661 | 1.0000 | 1.0000 | 0.9760 | 0.9767 |
| Hydra 22K | 0.641 (IQR 0.056) | 0.623 (IQR 0.063) | 418 | 418 | 0.4087 | 0.4090 | 0.8732 | 0.8737 | 0.9274 | 0.9274 |
| Mammoth | 0.263 (IQR 0.029) | 0.255 (IQR 0.016) | 233 | 233 | 0.8073 | 0.8080 | 0.9634 | 0.9623 | 0.9816 | 0.9816 |
| Swiss Roll 15K | 0.336 (IQR 0.007) | 0.345 (IQR 0.014) | 370 | 370 | 0.8874 | 0.8875 | 0.9575 | 0.9576 | 0.3863 | 0.3863 |

All 8 direct-path datasets (N ≤ 70,000) use the unchanged non-megascale path and stay within 0.0013 on Recall@15, Purity@15, and Global Sp at matched VRAM (CPU-1T non-unrolling max_abs_diff = 0.0). Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in both 0.16.0 and 0.16.1 (0 false triggers on controls).

---

## Independent 21-Dataset Open Benchmark (0.16.0 vs. 0.16.1)

Evaluated on 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator means (5-repeat median):** `mean_recall15` 0.6094 → 0.6096, `mean_trust15` 0.9794 → 0.9794, `mean_cont15` 0.9737 → 0.9738, `mean_global_spearman` 0.7916 → 0.7917, `mean_unroll` 0.9947 → 0.9947, misses vs. openTSNE 2 → 2.
- **20 non-1.3M sets (5 seeds):** Recall@15 -0.0001, Trust@15 +0.0000, Cont@15 +0.0000, Global Sp +0.0001, Purity@15 -0.0000, Centroid Sp +0.0084; 0/50 real false unrolls.
- **Evaluator wall time & memory (5 interleaved repeats):** 157.26 → 155.87 s; peak VRAM 1977.8 → 1977.8 MiB; peak RSS 21109.1 → 21107.9 MiB.
- **Curved & 1-D stress suite:** 40/40 curved sheets plus 3/3 narrow strips and 3/3 10:1 tall rolls (46/46); 0/20 rings/trefoil; 0/21 1-D curves up to sigma = 0.35.
- **1.3M mouse brain (5× median):** wall 4.304 → 4.322 s, VRAM 1976 → 1976 MiB, R15 0.1313 → 0.1306, T15 0.9515 → 0.9513, C15 0.9359 → 0.9361, Global Sp 0.9150 → 0.9150, p99 45.0 → 45.0, peak bin 462 → 486.
- **13.9M atlas (3 seeds, mean [median]):** wall 37.46 → 37.33 s (37.42 → 37.21 s), VRAM 2156 → 2156 MiB, peak bin 50,141 → 52,584, f4 0.0034 → 0.0067, alpha_geo = 0.0 (3/3).
- **Depth, shuffle, seed & role-swap nulls:** Depth 0/1 (Jurkat 10×) & 0/3 (Poisson/binary). Shuffle Zeisel 5× 0.98078 → 0.98009, CPU/GPU 0.97883 → 0.97825. Seed 0/5 flips across 10 real sets, PBMC68k R15 SD 0.00147 → 0.00114. Role-swap Jurkat max nov diff 0.313204, ref_drift = 0.0; LOCO AUROC 0.9508.
- **Structureless nulls (5× median, 50k / 200k / 400k):** 50D Gauss KS 0.0478→0.0473 / 0.0437→0.0439 / 0.0365→0.0317; 20D disc KS 0.0182→0.0207 / 0.0292→0.0292 / 0.0266→0.0270.
- **Ladder, skewed null & blobs8:** 50D ladder KS 0.0468→0.0473 / 0.0380→0.0376 / 0.0609→0.0283 (2M peak bin 25→19); 100D `Gamma(0.5)` KS 0.0960→0.0966 / 0.1000→0.0983 / 0.0978→0.0934 (0/9 fu); `blobs8` (`atlas_size=1500`) f4 ≥ 0.45 6/10→4/10.
- **CPU 4-thread & incremental timings:** 32-D 8 blobs (3× mean): N = 2k 3.566→3.634 s, 12k 7.197→7.053 s, 30k 17.382→17.076 s. CPU-1T frozen `partial_fit` 1k+300 6.719→0.616 s (10.9×), 10k+2k 4.431→1.847 s (2.4×; CUDA 0.381→0.390 s); joint 1.419→1.409 s.

### Independent Sealed-Tier Evaluation (Generation 2: 0.16.0 Slot 4/6 Complete)

Evaluated on 28 unseen datasets (18 real including 3 megascale >200k, 10 curved: 6 unrollable and 4 non-unrollable, plus 5 structureless nulls). **0.16.1** has bit-identical CPU `fit()` math for N ≤ 200,000 and makes no new sealed accuracy claims; the table below reports the completed **0.16.0** Generation 2 Slot 4/6 blind run.

On Slot 4/6, **0.16.0** passed with **7 nominal 95% wins and 0 losses** vs. live 0.15.1 (0/15 generalization strikes; real Trust@15 +0.0036 leaving 0 incumbents significantly better, real ARI +0.0130, curved R15 +0.0068, curved DEMaP +0.0020, unrolling 0.9968 [6/6]).

It recorded 0/27 sealed false unrolls, real wall +0.7%, curved wall −0.8%, and VRAM 0.9998×/0.9994×, at the cost of +9.9% null wall time and open-tier real Global Sp (−0.0025) and DEMaP (−0.0042) dips.

| Method | Real R15 (18) | Real T15 (18) | Real C15 (18) | Real GSp (18) | Real DEMaP (18) | Real CSp (16) | Real ARI (16) | Real Sil (16) | Curved R15 (10) | Curved C15 (10) | Curved DEMaP (10) | Unroll (6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.16.0** (Slot 4/6) | **0.2837** | 0.9547 | 0.9457 | 0.8400 | **0.7772** | 0.7631 | 0.2703 | 0.0306 | **0.7879** | **0.9987** | **0.7865** | **0.9968** (6/6) |
| MERIDIAN 0.15.1 (Slot 4 ctrl) | 0.2818 | 0.9511 | 0.9457 | **0.8410** | 0.7765 | **0.7672** | 0.2573 | 0.0252 | 0.7811 | 0.9984 | 0.7845 | 0.9960 (6/6) |
| MERIDIAN 0.15.0 (Slot 3/6) | 0.2820 | 0.9509 | 0.9457 | 0.8408 | 0.7767 | 0.7646 | 0.2639 | 0.0256 | 0.7812 | 0.9985 | 0.7845 | 0.9962 |
| AnchorMap 0.2.0 | 0.2691 | 0.9486 | 0.9439 | 0.8151 | 0.7556 | 0.7470 | 0.2360 | 0.0011 | 0.7304 | 0.9957 | 0.5759 | 0.2460 |
| openTSNE | 0.2785 | **0.9559** | 0.9455 | 0.5106 | 0.5475 | 0.4850 | 0.2243 | -0.0103 | 0.7453 | 0.9944 | 0.5135 | 0.4272 |
| UMAP 0.5.11 | 0.1261 | 0.9454 | 0.9459 | 0.5417 | 0.5893 | 0.5443 | 0.2845 | 0.1033 | 0.6490 | 0.9976 | 0.7024 | 0.8483 |
| PyMDE | 0.1157 | 0.9408 | **0.9504** | 0.5543 | 0.6263 | 0.4882 | 0.2889 | **0.1205** | 0.6167 | 0.9965 | 0.5791 | 0.4795 |
| PaCMAP | 0.1068 | 0.9370 | 0.9373 | 0.5779 | 0.6230 | 0.6096 | 0.2821 | 0.0956 | 0.6112 | 0.9971 | 0.5886 | 0.3272 |
| TriMAP | 0.1077 | 0.9326 | 0.9382 | 0.6171 | 0.6111 | 0.5961 | 0.2933 | 0.0579 | 0.5623 | 0.9977 | 0.5706 | 0.2808 |
| PHATE | 0.0857 | 0.8903 | 0.9305 | 0.6217 | 0.6234 | 0.5804 | **0.3237** | 0.0286 | 0.4539 | 0.9930 | 0.6235 | 0.8064 |
| PCA | 0.0240 | 0.8200 | 0.9145 | 0.7256 | 0.6607 | 0.6180 | 0.2151 | -0.0711 | 0.3465 | 0.9964 | 0.5602 | 0.2493 |
| MERIDIAN 0.13.0 (Slot 1/6) | 0.2816 | 0.9507 | 0.9459 | 0.8408 | 0.7767 | 0.7643 | 0.2634 | 0.0235 | 0.7798 | 0.9984 | 0.7844 | 0.9965 |
| MERIDIAN 0.12.0 (Slot 1 live) | 0.2801 | 0.9512 | 0.9458 | 0.8385 | 0.7737 | 0.7598 | 0.2668 | 0.0265 | 0.7812 | 0.9982 | 0.7791 | 0.9922 |

On real datasets, **0.16.0** is strictly #1 (95% significant over all 8 incumbents) on Recall@15, Global Sp, and DEMaP, and closes Trust@15 to 0.9547 (within 0.0012 of openTSNE's 0.9559, 0 incumbents significantly better), while trailing PyMDE on Cont@15 (0.9457 vs. 0.9504) and Silhouette (0.0306 vs. 0.1205) and PHATE on K-means ARI (0.2703 vs. 0.3237).

On curved datasets, **0.16.0** is strictly #1 over all 8 incumbents on Recall@15 (0.7879) and Cont@15 (0.9987), #1 by mean on DEMaP (0.7865) and unrolling (0.9968, 6/6 ≥ 0.90), and #2 on Trust@15 (0.9990 vs. openTSNE 0.9992, 0 incumbents significantly better).

On curved Global Sp, 0.16.0 ranks #6 of 9 (0.6618; AnchorMap, PaCMAP, TriMAP, and PCA are significantly higher). Earlier Generation 1 sealed tests showed 0.12.0 cut mean GPU VRAM by 51.3% vs. 0.10.1 (837.1 to 407.3 MiB) at parity.

---

## 71-Dataset Benchmark — 0.16.0 vs 0.16.1 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.16.0, MERIDIAN 0.16.1, and AnchorMap 0.2.0 ran interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; two warmup fits per worker) on one NVIDIA H100 (80 GB HBM3).

Centroid Spearman averages over the 55 non-null datasets in AnchorMap's published 15-method pool. Published competitor rows (`pub.`) report ranks from AnchorMap's published 15-method pool; `H100` rows report same-machine reruns. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MERIDIAN 0.16.1 (seed 0)** | 3.6102 (#1) | 3.7606 | 3.4096 | **0.4859** | 0.4793 | 0.4809 | **0.9602** | 0.9621 | 0.7648 | 0.7389 | **0.8583** | **0.3470** | 0.1336 | 0.311 / 0.456 |
| MERIDIAN 0.16.1 (3-seed) | 3.6121 ± 0.0428 | 3.7394 | 3.4422 | 0.4859 | 0.4794 | 0.4810 | 0.9604 | 0.9622 | 0.7644 | 0.7380 | 0.8566 | 0.3444 | 0.1332 | 0.317 / 0.457 |
| MERIDIAN 0.16.0 (seed 0) | **3.5823** (#1) | 3.7289 | **3.3868** | 0.4859 | **0.4794** | **0.4809** | 0.9601 | **0.9622** | 0.7657 | **0.7394** | 0.8581 | 0.3449 | **0.1341** | 0.309 / 0.447 |
| MERIDIAN 0.16.0 (3-seed) | 3.5887 ± 0.0398 | 3.7077 | 3.4299 | 0.4860 | 0.4795 | 0.4811 | 0.9604 | 0.9622 | 0.7647 | 0.7381 | 0.8559 | 0.3433 | 0.1331 | 0.316 / 0.455 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4829 | 0.4766 | 0.4736 | 0.9577 | 0.9608 | **0.7697** | 0.7206 | 0.8344 | 0.3444 | 0.1283 | **0.266** / **0.303** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4828 | 0.4766 | 0.4737 | 0.9576 | 0.9607 | 0.7706 | 0.7210 | 0.8362 | 0.3453 | 0.1282 | 0.265 / 0.306 |
| AnchorMap 0.2.0 (pub., s0) | 4.2902 (#2) | 4.3944 | 4.1514 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3361 (#3) | 6.1989 | 4.1856 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.8105 (#4) | 4.9507 | 6.9569 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3743 (#5) | **3.5211 (#1)** | 10.1785 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5724 (#6) | 6.4947 | 9.0093 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.16.1 matches 0.16.0 on 71 datasets (3-seed Overall Rank 3.6121 vs. 3.5887; seed-0 3.6102 vs. AnchorMap's 4.2902), sweeps published AnchorMap **7 of 7** at seed 0, and stays level with H100 AnchorMap on ARI (0.3444 vs. 0.3453) and Silhouette (0.1332 vs. 0.1282), while t-SNE leads Local Rank (3.5211).

Mean GPU wall time is 0.457 s vs. 0.455 s in 0.16.0 (median 0.317 vs. 0.316 s), with mean VRAM 0.433 GB (vs. 0.433 GB in 0.16.0 and 0.437 GB for AnchorMap; max VRAM unchanged at 2.325 GB vs. AnchorMap's 1.247 GB).

**Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.16.1 DEMaP 0.9973 and LCMC@10 0.8697 in 0.543 s (0.16.0: 0.9972 / 0.8706 in 0.496 s; AnchorMap 0.2.0: 0.3884 / 0.7871 in 0.307 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.16.1).*

---

## Honest Trade-Offs and Limitations

- **High-D nulls & 1.3M density:** Empirical-Bayes `gamma*` cuts 400k/2M 50-D Gauss KS (0.0365 to 0.0317 and 0.0609 to 0.0283) and 400k `Gamma(0.5)` KS (0.0978 to 0.0934, 0/9 false unrolls), while AnchorMap stays faster on 71 datasets (0.306 vs. 0.457 s). 13.9M peak bin shifts 50,141→52,584 (mean over 3 seeds; seed-0 dropped 38,207→34,665).
- **Direct-path parity & `metric="precomputed"`:** Non-megascale `fit()` (N ≤ 200,000) is unchanged from 0.16.0 (0.0 CPU-1T non-unrolling diff); `metric="precomputed"` clamps `perp` to `k_eff − 1`.
- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **CPU default grid & warm Numba cache:** Default `grid_size = None` uses 256 (N ≤ 16,384) / 512 (N > 16,384) on CPU in both `fit()` and frozen `partial_fit()`. Single-thread CPU determinism (max_abs_diff = 0.0) holds on a warm Numba cache.
- **CUDA & CPU test suites:** Full CUDA+CPU pytest passes 230/230 (0 failures) and CPU-4T CI passes 185/185 (45 skipped, 0 failures). Repeatability `dd`, `:98` (sparse-dense), `:58` (scale invariance), and `v090` CUDA-graph parity all pass 10/10 on CUDA (min 0.999991 / 0.999991 / 0.999983 / 0.9834).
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

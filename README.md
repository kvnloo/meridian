# MERIDIAN (meridian-embed 0.15.1)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)


https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**Multi-Scale Particle-Mesh Manifold Embedding with Zero Dataset-Specific Tuning Knobs**

MERIDIAN embeds tabular, single-cell, genomic, and metric-graph data into 2D, 3D, or general d-dimensional maps with one default call (`MERIDIAN().fit_transform(X)`).

It supports dense arrays, sparse CSR/CSC/COO matrices, backed AnnData `.h5ad` files on CPU and CUDA, compiled multi-core CPU kernels, and zero-drift `transform()` with calibrated out-of-distribution (OOD) diagnostics.

> **Scope and constants:** MERIDIAN uses zero dataset-specific tuning knobs, not zero constants; fixed dimensionless constants and sweeps are listed in [`docs/design-constants.md`](docs/design-constants.md).

> Above `atlas_size` (default 200,000), it switches to streaming landmark-atlas projection with frozen Sinkhorn balancing and all-row 512-point chart refinement.

> Both `fit()` and joint `partial_fit(freeze_reference=False)` share the whole-patch population objective; only `metric="precomputed"` and opt-in `compression > 0` use the legacy 64-anchor path. Geodesic unrolling runs for `n_components == 2` only (with selective parent splitting when `alpha_geo > 0`), and CPU fits use IVF k-NN when `len(centroids) > n_probe`.

![MERIDIAN 0.9.0 benchmark summary](docs/meridian-v090-benchmarks.png)
*Measured on MERIDIAN 0.9.0 vs 0.8.0 (see the 0.15.1 tables below for current timings, VRAM, and accuracy). Panel D grey line is a pre-release build before anchoring the CUDA-graph pool, not 0.8.0.*

---

## Highlights in 0.15.1

MERIDIAN 0.15.1 is a speed patch on top of 0.15.0 (bit-identical `0.0` CPU non-unrolling output; unrolling runs with `alpha_geo > 0` can differ when non-unrolling or small fragmented patches stay unsplit; no new sealed accuracy claims): it adds batched GPU `eigvalsh`, `bmm` covariance, and selective parent splitting.

- **Zero-math-change geodesic speedups (`geodesic.py`):** Replaces single-threaded CPU LAPACK `eigvalsh` on large patch batches (`B >= 32`) with batched GPU `torch.linalg.eigvalsh`, switches patch covariance to size-bucketed `torch.bmm`, vectorizes 2-hop `_centroid_1d_deficit`, fuses weighted/unweighted centroid passes, and extends exact `float64` GPU APSP down to 48 nodes.
- **Selective parent splitting (`geodesic.py`):** When `alpha_geo > 0`, collapses non-unrolling parent Voronoi cells (`alpha_patch == 0`) back to their unsplit centroids while preserving turn-split sub-patches on unrolling sheets (mixed 5k Swiss roll + 20k Gauss cloud: effective patches 336.7 → 240.7, wall 0.905 → 0.828 s, `roll_sp` 0.9872).
- **Packaging clarity (`README.md`):** Highlights `pip install "meridian-embed[cuda]"` in Quick Start so GPU users install `cuda-bindings` for native kernels (and guards `D_x < 2` in the new CUDA branch of `_centroid_1d_deficit`).
- **Open non-derived / cliff constants (4 — unchanged from 0.15.0):** `_incremental.py:618-619`, `meridian.py:342,344,427`, `ood.py:337` (`gamma = 0.5`), and `geodesic.py:501` (`(1 - H_2(p))^2` exponent `2`). Also adds the 0.5/0.5 gradient-blend sweep (`beta_res`) to `docs/design-constants.md`.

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

## Direct-Path Benchmark: 0.15.0 vs 0.15.1 (NVIDIA H100, 5 Interleaved Repeats)

Measured with default `MERIDIAN(device="cuda", seed=rep)` in one session via persistent pipe workers running strictly interleaved repeats (1 untimed warmup plus 5 timed repeats per dataset; median and IQR).

| Dataset | Time 0.15.0 (s) | Time 0.15.1 (s) | VRAM 0.15.0 (MiB) | VRAM 0.15.1 (MiB) | Recall@15 0.15.0 | Recall@15 0.15.1 | Purity@15 0.15.0 | Purity@15 0.15.1 | Global Sp 0.15.0 | Global Sp 0.15.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MNIST Digits 70K | 0.878 (IQR 0.035) | 0.821 (IQR 0.006) | 902 | 902 | 0.3846 | 0.3846 | 0.9580 | 0.9583 | 0.6586 | 0.6588 |
| Fashion-MNIST 70K | 0.863 (IQR 0.002) | 0.826 (IQR 0.003) | 906 | 906 | 0.3975 | 0.3973 | 0.7838 | 0.7836 | 0.8881 | 0.8878 |
| Heart 60K | 0.857 (IQR 0.033) | 0.819 (IQR 0.024) | 852 | 852 | 0.3420 | 0.3419 | 0.7246 | 0.7244 | 0.7982 | 0.7980 |
| Immune 33K | 0.913 (IQR 0.063) | 0.887 (IQR 0.104) | 637 | 637 | 0.2819 | 0.2818 | 0.9358 | 0.9356 | 0.9512 | 0.9511 |
| Hierarchical Tree 30K | 0.657 (IQR 0.049) | 0.609 (IQR 0.017) | 505 | 505 | 0.1682 | 0.1699 | 1.0000 | 1.0000 | 0.9765 | 0.9768 |
| Hydra 22K | 0.574 (IQR 0.028) | 0.579 (IQR 0.028) | 419 | 419 | 0.4096 | 0.4092 | 0.8738 | 0.8738 | 0.9271 | 0.9271 |
| Mammoth | 0.239 (IQR 0.031) | 0.254 (IQR 0.032) | 234 | 234 | 0.8008 | 0.8044 | 0.9596 | 0.9593 | 0.9816 | 0.9815 |
| Swiss Roll 15K | 0.345 (IQR 0.034) | 0.323 (IQR 0.013) | 371 | 371 | 0.8793 | 0.8806 | 0.9566 | 0.9569 | 0.3871 | 0.3871 |

6 of 8 direct benchmarks run faster than 0.15.0 (MNIST, Fashion-MNIST, and Heart exceed run-to-run spread; up to 57 ms faster) with identical VRAM and accuracy within 0.004 (Immune Purity@15 dips −0.0002, beyond spread). Extended unrolling battery (`benchmarks/unroll_battery.py --extended`, 50 cases): 49/50 in both 0.15.0 and 0.15.1 (0 false triggers on controls).

---

## Independent 21-Dataset Open Benchmark (0.15.0 vs. 0.15.1)

Evaluated on 21 independent open datasets (NVIDIA H100 CUDA, frozen evaluator with `trust15`/`cont15` on a shared 3,000-point probe for N > 5,000):

- **Full evaluator means (5-repeat median):** `mean_recall15` 0.6053 → 0.6058, `mean_trust15` 0.9770 → 0.9770, `mean_cont15` 0.9737 → 0.9737, `mean_global_spearman` 0.7925 → 0.7921, `mean_unroll` 0.9936 → 0.9937, misses vs. openTSNE 4 → 4.
- **20 non-1.3M sets (5 seeds):** Recall@15 -0.00012, Trust@15 +0.00003, Cont@15 -0.00001, Global Sp +0.00003, Purity@15 +0.00026, Centroid Sp -0.00769; 0/50 real false unrolls.
- **Evaluator wall time & memory (5 interleaved repeats):** 146.57 → 147.32 s (143.51–155.45 vs. 145.39–153.84 s); peak VRAM 1977.6 → 1978.1 MiB; peak RSS 21106.4 → 21106.9 MiB.
- **Curved & 1-D stress suite:** 40/40 curved sheets plus 3/3 narrow strips and 3/3 10:1 tall rolls (46/46); 0/20 rings/trefoil; 0/21 1-D curves up to `sigma = 0.35`.
- **1.3M mouse brain (5× median):** wall 4.120 → 4.099 s, VRAM 1977 → 1977 MiB, R15 0.1308 → 0.1306, T15 0.9511 → 0.9512, C15 0.9367 → 0.9368, Global Sp 0.9139 → 0.9139, p99 36.0 → 36.0, peak bin 422 → 402.
- **13.9M atlas (3 seeds, mean [median]):** wall 36.21 → 35.96 s (35.73 → 35.91 s), VRAM 2167 → 2173 MiB, peak bin 38,649 → 42,384, f4 0.0113 → 0.0123, `alpha_geo = 0.0` (3/3).
- **Depth, shuffle, seed & role-swap nulls:** Depth 0/1 (Jurkat 10×) & 0/3 (Poisson/binary). Shuffle Zeisel 5× 0.97438 → 0.97477, CPU/GPU 0.98271 → 0.98253. Seed 0/5 flips across 10 real sets, PBMC68k R15 SD 0.00117 → 0.00089. Role-swap Jurkat max nov diff 0.313204, `ref_drift = 0.0`; LOCO AUROC 0.9508.
- **Structureless nulls (5× median, 50k / 200k / 400k):** 50D Gauss KS 0.0476→0.0470 / 0.0425→0.0428 / 0.0288→0.0292; 20D disc KS 0.0299→0.0292 / 0.0460→0.0462 / 0.0414→0.0412.
- **Ladder, skewed null & CPU timings:** 50D ladder (50k/250k/2M) peak bin 3→4 / 5→4 / 30→23; 100D `Gamma(0.5)` (65k/200k/400k) KS 0.0870 / 0.0897 / 0.0882 (0/9 false unrolls); epoch 600→700 rotation 0.4159° / 0.0127° / 0.0691°.
- **CPU 4-thread & incremental timings:** 32-D 8 blobs (3× mean, matched Numba cache): N = 2k 3.099→3.039 s, 12k 7.172→7.074 s, 30k 19.812→19.475 s (faster 3/3). CPU-1T `partial_fit` faster 2/2 (frozen 6.172→6.134 s, joint 1.334→1.283 s). Wide D = 36,601 (N = 120): 0.1648 s, finite.

### Independent Sealed-Tier Evaluation (Generation 2: 0.15.0 Slot 3/6 Complete; 0.15.1 Speed Patch)

Evaluated on 28 unseen datasets (18 real including 3 megascale >200k, 10 curved: 6 unrollable and 4 non-unrollable, plus 5 structureless nulls). **0.15.1** is a speed patch with `0.0` CPU non-unrolling diff vs. 0.15.0 (unrolling runs with unsplit non-sheet patches can differ) and makes no new sealed accuracy claims.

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

## 71-Dataset Benchmark — 0.15.0 vs 0.15.1 vs AnchorMap 0.2.0 (15 Methods, NVIDIA H100)

MERIDIAN 0.15.0, MERIDIAN 0.15.1, and AnchorMap 0.2.0 ran interleaved across 3 seeds (0, 1, 2; 639 fits, 0 errors; two warmup fits per worker) on one NVIDIA H100 (80 GB HBM3).

Centroid Spearman averages over the 55 non-null datasets in AnchorMap's published 15-method pool. Published competitor rows (`pub.`) report ranks from AnchorMap's published 15-method pool; `H100` rows report same-machine reruns. Per-column winners among seed-0 rows are bolded.

| Method (Seed 0 / 3-Seed Mean ± SD) | Overall Rank (15) | Local Rank | Global Rank | LCMC@10 | kNN@10 | R15 | Trust@10 | Cont@10 | Global Sp | DEMaP | Centroid Sp (55) | K-means ARI | Silhouette | Med / Mean Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERIDIAN 0.15.1 (seed 0) | **3.7630** (#1) | 3.9824 | **3.4704** (#1) | **0.4896** | 0.4783 | **0.4797** | 0.9576 | 0.9618 | 0.7685 | **0.7372** | 0.8516 | 0.3376 | 0.1262 | 0.286 / 0.426 |
| MERIDIAN 0.15.1 (3-seed) | 3.7671 ± 0.0056 | 4.0387 | 3.4048 | 0.4896 | 0.4785 | 0.4796 | 0.9579 | 0.9618 | 0.7681 | 0.7364 | 0.8560 | 0.3366 | 0.1253 | 0.286 / 0.426 |
| MERIDIAN 0.15.0 (seed 0) | 3.7940 (#1) | 4.0352 | 3.4724 (#1) | 0.4896 | **0.4785** | 0.4797 | **0.9576** | **0.9618** | 0.7683 | 0.7368 | **0.8527** | 0.3405 | 0.1270 | 0.285 / 0.428 |
| MERIDIAN 0.15.0 (3-seed) | 3.7763 ± 0.0160 | 4.0458 | 3.4170 | 0.4897 | 0.4787 | 0.4797 | 0.9580 | 0.9617 | 0.7679 | 0.7363 | 0.8548 | 0.3370 | 0.1252 | 0.286 / 0.432 |
| AnchorMap 0.2.0 (H100 s0) | — | — | — | 0.4823 | 0.4761 | 0.4732 | 0.9571 | 0.9605 | **0.7699** | 0.7207 | 0.8403 | **0.3433** | **0.1283** | **0.269** / **0.297** |
| AnchorMap 0.2.0 (H100 3-seed) | — | — | — | 0.4827 | 0.4765 | 0.4737 | 0.9575 | 0.9608 | 0.7706 | 0.7215 | 0.8376 | 0.3421 | 0.1286 | 0.262 / 0.295 |
| AnchorMap 0.2.0 (pub., s0) | 4.3196 (#2) | 4.4014 | 4.2105 | — | — | — | — | — | — | — | — | — | — | — |
| NCVis+ (pub.) | 5.3122 (#3) | 6.1532 | 4.1909 | — | — | — | — | — | — | — | — | — | — | — |
| DREAMS (pub.) | 5.7843 (#4) | 4.9049 | 6.9569 | — | — | — | — | — | — | — | — | — | — | — |
| t-SNE (pub.) | 6.3407 (#5) | **3.4577 (#1)** | 10.1846 | — | — | — | — | — | — | — | — | — | — | — |
| TorchDR UMAP (pub.) | 7.5678 (#6) | 6.4947 | 8.9986 | — | — | — | — | — | — | — | — | — | — | — |

MERIDIAN 0.15.1 ranks #1 of 15 overall (seed-0 3.7630, 3-seed 3.7671 ± 0.0056 vs. AnchorMap 0.2.0's 4.3071) and sweeps published AnchorMap on **7 of 7** ranking metrics at seed 0, while t-SNE leads on Local Rank (3.4577 vs. 3.9824).

Mean GPU wall time improves on all 3 seeds (0.432 → 0.426 s; median 0.286 → 0.286 s), with mean VRAM 0.432 GB (vs. 0.432 GB in 0.15.0 and 0.438 GB for AnchorMap; max VRAM 2.325 GB vs. AnchorMap's 1.247 GB).

**Swiss Roll (N = 20,000, seed 0):** MERIDIAN 0.15.1 DEMaP 0.9955 and LCMC@10 0.8586 in 0.492 s (0.15.0: 0.9954 / 0.8587 in 0.475 s; AnchorMap 0.2.0: 0.3890 / 0.7878 in 0.337 s).

![MERIDIAN embedding gallery](docs/meridian-v070-embeddings.png)

*Embedding gallery rendered on MERIDIAN 0.7.0 (not yet re-rendered for 0.15.1).*

---

## Honest Trade-Offs and Limitations

- **Speed vs. AnchorMap & native CUDA extra:** 0.15.1 speeds up beyond spread on 71-dataset mean (0.432 → 0.426 s), MNIST/Fashion-MNIST/Heart, 1.3M (4.120 → 4.099 s), CPU-4T (12k/30k), joint `partial_fit`, and mixed sheet+cloud (13.9M mean −0.26 s within a 2.39 s range; median 35.73 → 35.91 s), while AnchorMap 0.2.0 stays faster on 71 datasets.
- **Cluster separation vs. AnchorMap:** AnchorMap 0.2.0 retains a lead on 71-dataset 3-seed K-means ARI (0.3421 vs. 0.3366) and Silhouette (0.1286 vs. 0.1253).
- **Unrolled sheets wrapping around neighboring groups:** On `three_parallel_shells_50d_15k` (seed 0), unrolling shifts centroid distances while preserving local neighborhoods (0.968 coiled in 0.10.1 vs. 0.861 unrolled in 0.11.0).

![Three parallel shells 0.10.1 vs 0.11.0](docs/meridian-v011-three-shells.png)
*`three_parallel_shells_50d_15k` (seed 0): MERIDIAN 0.10.1 (left, coiled, centroid Spearman 0.968) vs. MERIDIAN 0.11.0 (right, unrolled, centroid Spearman 0.861).*

- **CPU default grid & warm Numba cache:** Default `grid_size = None` uses 256 (N ≤ 16,384) / 512 (N > 16,384) on CPU and 512 in frozen `partial_fit()`. Single-thread CPU determinism (`max_abs_diff = 0.0`) holds on a warm Numba cache.
- **CUDA & CPU test suites:** Full CUDA+CPU pytest passes 201/201 (0 failures) and CPU-4T CI passes 163/163 (38 skipped, 0 failures). Repeatability `dd`, `:98` (sparse-dense), and `:58` (scale invariance) all pass 10/10 on CUDA (min 0.999971 / 0.999958 / 0.999846); `test_v090_cuda_graph_mesh_parity_and_multigpu` passed 7/10 in 0.15.0 and 7/10 in 0.15.1.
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

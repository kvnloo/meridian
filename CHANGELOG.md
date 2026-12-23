# Changelog

## 0.16.1 (2026-12-22)

### Improved & Fixed (Zero-Constant Sinkhorn `gamma*`, Exact-Hit Cancellation Fix, `10.9×` Frozen CPU `partial_fit`, PR #17 Constant-Row Guard, Open Cliffs `4 → 3`)
- **Zero-constant empirical-Bayes Sinkhorn damping (`src/meridian/_atlas.py`, `src/meridian/meridian.py`, `src/meridian/ood.py`, `src/meridian/_incremental.py`):** Replaced fixed `gamma = 0.5` (`ood.py:343`, closing open non-derived constant #4!) with `fit_atlas_sinkhorn_gamma` (`gamma* = CV_0 / (1 + CV_0)` from unweighted atlas occupancy overdispersion `CV_0 = std(c_0) / mean(c_0)`, zero loops; persisted in `save()`/`load()` with `0.5` legacy checkpoint fallback). Slashes 2M 50-D Gaussian radial KS `2.15×` (`0.0609 → 0.0283`, 2M peak bin `25 → 19`), cuts 400k 50-D Gaussian KS (`0.0365 → 0.0317`, `f4` `−28%`), and cuts 400k 100-D `Gamma(0.5)` KS (`0.0978 → 0.0934`, `0/9` false unrolls) while preserving 20-D disc KS (`0.0266 → 0.0270`) and 1.3M accuracy.
- **Exact self-match float32 cancellation guard (`src/meridian/ood.py`):** Zeroes `d[:, 0]` before OOD scoring and local affinity calibration whenever query coordinates match `X_ref[idx[:, 0]]` bit-for-bit, raising 400k atlas anchor self-hits from `64.5%` to `99.99%` at zero overhead.
- **Faster frozen CPU `partial_fit` (`src/meridian/_incremental.py`):** Aligned default CPU grid size for `N <= 16,384` from `512 → 256` (matching `fit()`, `~3×` speedup) and added `_FrozenRefField2D` to precompute static `Y_ref` Cauchy repulsion potential/force grids once via exact linear superposition (`~3–4×` further speedup, `ref_drift = 0.0`, keeping fused CUDA 2-D FFT for `M > 1024`), cutting CPU-1T frozen `partial_fit` `10.9×` on `1k+300` (`6.719 → 0.616 s`) and `2.4×` on `10k+2k` (`4.431 → 1.847 s`; CUDA `0.381 → 0.390 s`).
- **Constant-row correlation guard (`src/meridian/_metrics.py`, `src/meridian/meridian.py`, `tests/test_metrics_anndata.py`):** Preserves merged community PR #17 (`c86e2ceb`) cleanly zeroing constant-variance rows in `_center_rows` before unit-normalization under `metric="correlation"` (zero change on Euclidean/cosine fits).
- **Verification & docs (`README.md`, `docs/design-constants.md`, `tests/test_v0161_*.py`):** Added full 13-column promoted `v0.16.0` `gen_2` Sealed Slot `4/6` table (`7` nominal 95% wins, `0` losses vs. live `0.15.1`) and Quick Start `metric="cosine"` tip for unscaled scRNA-seq PCA; `230/230` CUDA+CPU pytest and `185/185` CPU-4T CI green on rebased head; CUDA repeatability `dd/ds/l58/v090` all `10/10`; `0.0` warm-cache CPU-1T non-unrolling `fit()` diff; `blobs8` (`atlas_size=1500`) f4 ≥ 0.45 improved `6/10 → 4/10` (`mean 0.4915 → 0.4078`). **Open non-derived / cliff constants reduced from `4` to `3`:** `_incremental.py:759-760`, `meridian.py:344,346,429`, `geodesic.py:500`.

## 0.16.0 (2026-12-22)

### Added & Improved (Entropy-Preserving SNN Cosine Rescaling + Canonical Multi-Scale Shell)
- **Entropy-preserving SNN cosine affinity rescaling (`src/meridian/primitives.py`, `src/meridian/_cpu.py`, `src/meridian/meridian.py`, `src/meridian/_incremental.py`):** Computes exact shared-nearest-neighbor cosine overlap `S_ij = <p_i, p_j> / (||p_i|| ||p_j||)` on the initial `perp = 2 * k_local` Gaussian shell, rescales row-normalized distances `d_eff = d_norm / clamp(S_ij, 1e-6)^0.25` (overflow-free across `1e-35` to `1e+35`), and recalibrates `p_loc` and `p_gauss` at canonical `perp = 3 * k_local` and `mix = k_local / perp = 1/3` (clamping `perp <= k_eff - 1` on `metric="precomputed"`) while keeping raw `sigma_local` unchanged for OOD novelty and `transform()`. Uses `int32` indices with scale-proportional GPU searchsorted chunking (71-dataset mean VRAM `0.433 GB`, max unchanged at `2.325 GB`) and a compiled parallel two-pointer Numba CPU kernel matching GPU `< 1e-5` (`CPU-4T` blobs faster 3/3 by 9–19%).
- **Community PR #15 (`c1d8c9b3`) & tests (`tests/test_v016_snn.py`, `tests/test_v0151_geodesic.py`, `tests/test_density_cap.py`, `tests/test_affinity_and_geodesic_invariants.py`, `src/meridian/_metrics.py`):** Preserves PR #15's boolean 2-hop adjacency, CUDA `float64` cast, and complex/temporal dtype guards; adds `del D_raw` in both precomputed parsers, `test_centroid_1d_deficit_cuda_f32_f64_parity`, and 5 SNN parity/invariance/extreme-scale (`1e±35`)/OOD tests.

### Verification & Open Constants
- **71-dataset 15-method benchmark (3 seeds, NVIDIA H100 vs. `c1d8c9b3`):** Overall Rank `3.7706 → 3.6230` (`−0.1476`, seed-0 `3.6062`), Local Rank `4.0352 → 3.7453` (`−0.2899`), `7/7` sweep over published AnchorMap at seed 0, level with H100 AnchorMap on 3-seed K-means ARI (`0.3350 → 0.3448` vs. `0.3446`) and Silhouette (`0.1252 → 0.1328` vs. `0.1282`), mean VRAM `0.432 → 0.433 GB` (max `2.325 GB`).
- **Open-21, direct `bench8`, nulls & tests:** Open-21 5× median Recall@15 `0.6056 → 0.6096`, Trust@15 `0.9769 → 0.9795`, Cont@15 `0.9737 → 0.9738`, unroll `0.9937 → 0.9946`, misses vs. openTSNE `4 → 2`; direct `bench8` medians raise Recall@15 on 6/8 and Purity@15 on 5/8 (+21–110 ms on 7/8); 20-D disc KS cut 36–41% (`0.0416 → 0.0267` at 400k); 1000:1 skew `G_light +0.028`; 13.9M atlas faster `38.98 → 38.62 s`; `211/211` CUDA+CPU pytest and `172/172` CPU-4T CI green; CUDA repeatability `dd/ds/l58/v090` all `10/10`. Trade-offs: 400k/2M 50-D Gauss KS `0.0288 → 0.0375` / `0.0439 → 0.0610`, 100-D `Gamma(0.5)` KS `0.0858–0.0928 → 0.0967–0.0998`, `blobs8` (`atlas_size=1500`) f4 ≥ 0.45 `3/10 → 4/10`, tighter megascale peak bins (`1.3M` median `353 → 458`, `13.9M` mean `36,293 → 54,640`), 71-dataset Global Sp `0.7678 → 0.7645` and LCMC@10 `0.4896 → 0.4859`, and frozen CPU `partial_fit` `4.58 → 6.44 s`.
- **Open non-derived / cliff constants:** 4 remaining (unchanged from 0.15.1: `_incremental.py:618-619`, `meridian.py:343,345,428`, `ood.py:337`, `geodesic.py:500`).

## 0.15.1 (2026-12-22)

### Performance (Speed Patch; `0.0` CPU Non-Unrolling Parity; Unrolling Runs With Unsplit Patches Can Differ)
- **Zero-math-change geodesic speedups (`src/meridian/geodesic.py`):** Switched `_batched_patch_thickness` to sorted size-bucketed `torch.bmm(P.T, P)` (preserving strict `_cov_chunk_rows` single-patch fallback), dispatched `torch.linalg.eigvalsh` on CUDA for `batch >= 32` (`44.9×` faster than single-threaded CPU LAPACK at `1,058 × 50 × 50`), vectorized 2-hop `_centroid_1d_deficit` via sparse `A1 @ A1 + A1` + batched GPU `eigvalsh`, fused weighted/unweighted centroid passes, used in-place diagonal update in CUDA `_smacof`, and lowered exact `float64` GPU `_apsp_gpu` threshold from `128` to `48` nodes.
- **Selective parent splitting (`src/meridian/geodesic.py`, `tests/test_v0151_geodesic.py`):** Collapsed non-unrolling parent Voronoi cells (`alpha_patch == 0`) back to their unsplit centroids when `alpha_geo > 0`, cutting mixed `5k` Swiss roll + `20k` Gauss cloud effective patches `336.7 → 240.7` (`−28.5%`) and wall time `0.905 → 0.828 s` (`−8.5%`) at identical `alpha` (`roll_sp` `0.9882 → 0.9872`).
- **Packaging & documentation (`README.md`, `docs/design-constants.md`, `src/meridian/geodesic.py`):** Added `pip install "meridian-embed[cuda]"` prominently to Quick Start, added the promoted 0.15.0 `gen_2` Sealed Slot 3/6 table, guarded `D_x < 2` in the new CUDA branch of `_centroid_1d_deficit`, and added the half-sided `beta_res` (`0.00–0.50`) sweep to `docs/design-constants.md`.

### Verification & Open Constants
- **Benchmarks (`0.15.0 → 0.15.1`):** `suite71` rank #1 (`s0` 3.7940 → 3.7630, 3-seed 3.7763 ± 0.0160 → 3.7671 ± 0.0056, 7/7 sweep vs. AnchorMap, wall faster on all 3 seeds 0.432 → 0.426 s); `bench8` faster 6/8 (MNIST `0.878 → 0.821 s`, Fashion-MNIST `0.863 → 0.826 s`, Heart `0.857 → 0.819 s` exceed spread) with accuracy within `0.004`; 1.3M mouse brain faster `4.120 → 4.099 s` (`mx2k 422 → 402`, VRAM `1,977 MiB`); 13.9M atlas mean `36.21 → 35.96 s` within a `2.39 s` range (median `35.73 → 35.91 s`); CPU-4T 12k/30k & joint `partial_fit` faster beyond spread; `0.0` CPU-1T non-unrolling parity; `49/50` `unroll_ext`; `270/270` CPU `e3` 0 thrown; CUDA repeatability `10/10` DD, DS & L58.
- **Tests:** Full CUDA+CPU pytest **201 passed, 0 failed**; CPU-4T CI **163 passed, 38 skipped, 0 failed**; no-`anndata` 18/18 skipped.
- **Open non-derived / cliff constants remaining:** 4 (unchanged from 0.15.0: `src/meridian/_incremental.py:618-619`, `src/meridian/meridian.py:342,344,427`, `src/meridian/ood.py:337`, `src/meridian/geodesic.py:501`).

## 0.15.0 (2026-12-21)

### Changed & Canonicalized
- **Continuous Euler-Betti + Shannon-entropy 1-D geodesic deficit & exact GPU APSP (`src/meridian/geodesic.py`):** Deleted the hard `MIN_SHEET_MEDIAN_DEG = 4.0` integer degree veto and replaced it with continuous `e_1d = max(e_topo, e_spec)` (exponent `2` at `geodesic.py:446` tracked openly as non-derived constant #4), combining Euler's first-Betti surface deficit `e_topo = max(0, 1 - (|E| - |V| + 1) / |V|)` (exact algebraic short-circuit for trees since `e_bend <= 1.0`) with the 2-hop tangent-plane squared Shannon binary-entropy deficit `e_spec = (1 - H_2(p))^2`. Added exact `float64` GPU Bellman-Ford APSP (`128 <= n_c <= 2048`, bit-identical to `scipy.shortest_path`) and lazy patch thickness evaluation (`e_topo < e_bend` only) to recover megascale and suite speed. Eliminates 3/3 false triggers on noisy 3-D helices (`sigma = 0.15`) while keeping 46/46 curved sheets, 0/20 rings/trefoil, 0/21 1-D curves, and 49/50 on the extended unrolling battery.
- **Unified joint incremental objective (`src/meridian/_incremental.py`):** `partial_fit(freeze_reference=False)` now builds the identical whole-patch `build_population_state` objective as `fit()` when `compression == 0` and `M_macro >= 4` (matching full refits on `hier16` and `digits`; leaving only `metric="precomputed"` and opt-in `compression > 0` on the legacy 64-anchor law).
- **Codebase deduplication, CPU `float64` repulsion fix & dead-code retirement (`_charts.py`, `_charts_cuda.py`, `_cpu.py`, `primitives.py`, `_atlas.py`, `_nd.py`, `meridian.py`, `megascale.py`):** Centralized all 13 local chart constants into `_CHART_CONST` across all 7 backends, deduplicated `default_n_macro` and `far_rank_scores`, routed CPU `float64` repulsion cleanly through the unified PyTorch FFT path, removed 11 unused imports and stale `v0.9` docstrings, and retired unreachable legacy internal symbol groups (−402 net lines in `src/`: +426 / −828).

### Verification & Open Constants
- **Benchmarks (`0.14.0 → 0.15.0`):** `suite71` rank #1 (`s0` 3.7387 → 3.7556, 3-seed 3.7582 ± 0.0241 → 3.7714 ± 0.0153, 7/7 sweep vs. AnchorMap, VRAM tied 0.432 GB, wall 0.454 → 0.465 s); Open-21 5-repeat median `mean_recall15` 0.6061 → 0.6057, `mean_global_spearman` 0.7920 → 0.7924, `eval_wall_s` 166.80 → 168.60 s; 1.3M mouse brain exact accuracy parity (`Recall@15` 0.1296 → 0.1299, `Global Sp` 0.9137, `p99` 36.0, VRAM 1,977 MiB, wall 4.249 → 4.407 s); 13.9M atlas faster 36.80 → 36.68 s with lower peak bin (`39,948 → 33,363`); CPU-4T blobs faster 3/3; new 100-D `Gamma(0.5)` skewed null 0/9 false unrolls; CPU stability 270/270 0 thrown (`max_ratio` 2.475×); CUDA 90-epoch repeatability 10/10 DD, DS & L58.
- **Tests:** CPU-4T CI 161 passed / 38 skipped / 0 failed (added 7 tests in `tests/test_v015_geodesic.py`, 1 in `tests/test_v013_population.py`, and 1 CPU `float64` repulsion test in `tests/test_cpu.py`; retained all 4 live padded-FFT repulsion kernel tests via a local test helper; retired 4 dead-internal unit tests); no-`anndata` skip 18/18; full CUDA+CPU 198/199 (sole fail pre-existing `blobs8_voids` smoke flare).
- **Open non-derived / cliff constants remaining:** 4 (`src/meridian/_incremental.py:618-619`, `src/meridian/meridian.py:342,344,427`, `src/meridian/ood.py:337`, `src/meridian/geodesic.py:446`).

## 0.14.0 — 2026-12-21

Major GPU speed recovery, exact CUDA 90-epoch repeatability, and frozen `k_shell` symmetric-damped Sinkhorn atlas balancing, with zero new dataset-specific tuning knobs.

### Added
- **Frozen `k_shell` symmetric-damped Sinkhorn atlas balancing (`src/meridian/_atlas.py`, `src/meridian/meridian.py`, `src/meridian/ood.py`, `tests/test_v014_sinkhorn.py`):** On megascale atlases (`N > atlas_size` only; `N <= atlas_size` is untouched), fits a `float64` log-domain Sinkhorn dual potential once on the already-computed `k_shell` atlas graph (zero extra k-NN, ~60 ms; active-only centering keeps isolated atoms at exact 0.0) and applies 1-pass damped square-root scaling `p_{j|q} proportional to K_{qj} exp(+0.5 f_j)` (runs up to 30 iterations; cleared automatically if `partial_fit()` rebuilds the reference atlas) (row-max shifted with underflow fallback) while keeping OOD novelty strictly on raw distances. Persisted in `save()`/`load()` with backward-compatible `None` default. Cuts 400k 50D Gaussian KS 3.5× (0.1007 → 0.0286), 2M 50D ladder peak bin 1.9× (43 → 23, KS 0.0832 → 0.0447), and 13.9M atlas peak bin 39% (48,882 → 29,924), while lifting 1.3M mouse brain Recall@15 (0.1272 → 0.1298) and cutting p99 density (41.0 → 36.0) at zero 13.9M wall-time overhead (38.61 → 37.94 s).

### Changed & Improved
- **Fused GPU population kernels and target build (`src/meridian/_opt_cuda.py`, `src/meridian/_population.py`, `src/meridian/meridian.py`):** Fused 1-pass `float64` shared-memory `bary_moments_cuda` (2.86× faster at 200k × 384), precomputed constant `(sw, sb)` with 3-moment warp-shuffle `pop_stats` (96.5% of the HBM3 read floor), shared-memory CSR multi-component kernels with fused `pt_w` accumulation, single `pop_sums.zero_()` across levels, shift-centered GEMM + bounded `d_star` sharing, batched multi-component exact sort, CPU subset `scipy.linalg.eigh` + vectorized Cheeger sweep, and single-chunk zero-CSR-copy sparse guard. Cuts 8/8 direct benchmarks by 9–18%, 71-dataset 3-seed mean wall time by 10% (0.561 → 0.506 s, median 0.366 → 0.329 s), 1.3M mouse brain by 9.6% (4.692 → 4.241 s), and 9/9 null-control sizes by 5–15%, while keeping 15-method overall rank #1 (3.7715 ± 0.0202, 7/7 sweep vs. published AnchorMap).
- **Exact CUDA 90-epoch repeatability (`src/meridian/primitives.py`, `src/meridian/meridian.py`):** Accumulated `lm_mass` and `_lm_cnt` once per fit in `float64` instead of `float32` `scatter_add_` (0.000 ms/step overhead), lifting 90-epoch CUDA cosine repeatability from 1/10 → 10/10 (dense-dense, min 0.999956), 4/10 → 10/10 (dense-sparse, min 0.999958), and 2/10 → 10/10 (scale invariance > 0.999).
- **Sealed-tier documentation (`README.md`):** Recorded the promoted Generation 2 Sealed Slot 1/6 results for 0.13.0 (28 strictly unseen datasets; parity with 0.12.0 + nominal real DEMaP +0.0030 and curved unrolling +0.0043 gains, 0/27 false unrolls).

### Trade-Offs & Open Constant Cliffs
- On 1.3M cells, Sinkhorn trades small Trust@15 (0.9529 → 0.9514), Cont@15 (0.9380 → 0.9367), and Global Sp (0.9151 → 0.9138), and median peak bin ticks 469 → 480 (5-repeat mean drops 474.6 → 444.4) shifts; on toy `atlas_size = 2,000` (20k imbalanced blobs), rare-cluster Recall@15 dips 0.3344 → 0.3269 (`atlas_size = 5,000` rises 0.3154 → 0.3171). CPU 4-thread 3-repeat blobs sit 2–4% above 0.13.0 and `eval_full` host RSS ticks +56 MiB (21,079 → 21,135 MiB).
- **Open non-derived / cliff constants remaining:** 4 (`src/meridian/_incremental.py:610-611`, `src/meridian/meridian.py:354,356,439`, `src/meridian/geodesic.py:36`, `src/meridian/ood.py:337` [`gamma = 0.5` smooth non-derived dial]).

## 0.13.0 — 2026-12-21

Major repeatability, null-shape, and 71-dataset ranking upgrade powered by clean-room whole-patch population landmarks and backed-AnnData compatibility (PR #10), with zero new dataset-specific tuning knobs.

### Added
- **Backed AnnData (`.h5ad`) support (PR #10, thanks to `@kvnloo`):** Supports backed CSR, CSC, and dense AnnData matrices on both CPU and CUDA in `fit()`, `transform()`, and `embed_anndata()` via an explicit lazy boundary helper (fixing PR #10's `meridian.py:986` CUDA dense-loader guard), with exact `0.0` in-memory parity across dense, CSR, CSC, and COO inputs and clean test skipping when `anndata` is not installed (`tests/test_backed_anndata.py`, 18 tests).
- **Whole-patch population landmarks (`src/meridian/_population.py`):** Replaces `L = 64` random single-point macro anchors with all `M_macro` (`<= 384`) soft patches `(z_l, v_l)` via the exact parallel-axis identity (`t_var = 1.0`, one-ended frozen `eta = 0`), uniform row weights `p_i = 1 / N`, and unweighted patch frequencies `q_l = (1 / N) sum_j B_{jl}` (improving 1000:1 skew on Denyer random halves while modestly dipping on Zeisel; see README). Standardizes `a - a_0` via the exact cancellation-free shifted identity `da = e / ((r + r_0)(a + a_0))` (`e = ||y - z||^2 + t_var * v_l >= 0`) with 5-moment `float64` accumulation (`sw, sd, sd2, sb, sdb`) divided by `sw` and a relative-variance guard `var > 1e-10 * max(m2, 1e-24)` so tiny-radius components never suffer catastrophic cancellation (`0/270` thrown points and `max_ratio = 2.49×` across 270 stability fits).
- **Streamed weighted histogram CDF:** Exact `float64` stable sort for `<= 2^20` entries, and a two-pass `log1p`-warped `2^22`-bin `float64` weighted histogram CDF (`32 MiB`, uniform per-chunk scale sampling) for larger blocks (`819.5 MiB` peak transient build memory, `293.0 MiB` held at `200k × 384` in `0.162 s`, `max |ΔT| = 4.77e-6` vs. exact sort on KMNIST).
- **Hierarchical additive raw-`lam_2` Fiedler spectral partition:** Preserves full pooled ambient geometry (level 0, `w = 1.0`) while adding proper disconnected/weakly-bridged sub-levels scaled by the derived dimensional factor `(n_c / N)^(1 / (2 * out_dim)) = sqrt(R_c / R_pool)` under smooth conductance `w_pool = lam_2^2 / (lam_2^2 + c^2)` (`c = 1 / (k_knn * |C|)`), keeping stacked-dataset agreement above 0.12.0 (`0.8526` vs. `0.8339` across 4 `s10/s50 AB/BA` splits) with smooth `0 → 1` bridge continuity (`Δ = -0.0020`, `sd = 0.0033` on 2-comp; `Δ = -0.0029`, `sd = 0.0044` on 3-comp). Remaining weight at the depth cap (`_MAX_BLEND_DEPTHS = 4`) is folded into the current leaf so raw sub-level weights always sum to `1.0` (zero dropped weight), and disconnected components recurse internally for weak bridges.
- **Fused CUDA and vectorized CPU kernels (`_opt_cuda.py`, `_cpu.py`):** Shared-memory `bary_var_smem` (`L <= 512`), 2D/3D column-major `pop_grad_cuda`, CSR + shared-memory multi-component `pop_stats_cc_csr` / `pop_grad_cc_csr` (`n_comp <= 128`), and vectorized 2D `float32` `_lmc_pop_grad_2d_cpu`.
- **Tests (`tests/test_v013_population.py`):** Added 14 unit, parity, edge-case, and regression tests (CPU/CUDA vs. dense `float64` reference, streamed CDF vs. exact sort, `N < 8`, `gamma_macro = 0`, constant input, 3D/5D, `compression > 0`, `precomputed` `B_mask`, frozen/joint `partial_fit`, `save`/`load`, `20×5` fragmented components, nested 3-component isolation, isolated `-1` patch labels, constant-distance histogram zeroing, `blur = 0` exact coincidence, `_get_driver() is None` CUDA fallback, tiny-radius zero-cancellation slope, asymmetric 3-clique internal bridge split, 16-cluster nested-tree weight-sum conservation at caps 2/4/8, `q_n == 0` column masking, unassigned `-1` count correction, `(n_c/N)^(1/(2d))` exponent, and tiny `alpha_geo` target continuity).

### Changed
- **Stability and null calibration:** 71-dataset 3-seed rank improves `3.9464 ± 0.0810 → 3.7712 ± 0.0137` (`5.9×` tighter SD; global rank `3.7043 ± 0.1662 → 3.4286 ± 0.0179`, `9.3×` tighter SD; `7/7` per-metric ranks won vs. AnchorMap 0.2.0 `4.3002`). Centroid Spearman 5-seed SD tightens on `11/12` labeled open datasets (`1.2–5.6×`); PBMC68k Recall@15 SD tightens `6.2×` (`0.00872 → 0.00141`); Zeisel 5-shuffle improves `0.9557 → 0.9711`; CPU/GPU improves `0.9686 → 0.9835`. All 6/6 50D Gaussian and 20D uniform disc KS statistics drop (`50k/200k/400k`), Gaussian aspect reaches `1.002–1.003`, 50-D 2M ladder peak 2000×2000 bin drops `228 → 54` (`4.2×`, KS `0.1139 → 0.0844`, while four-fold power rises `0.0357 → 0.0545`, low; 250k four-fold drops `0.0495 → 0.0141`, peak bin `19 → 5`), `blobs8_voids` 10-repeat flares drop `5/10 → 1/10`, extended unrolling rises `96/102 → 99/102`, and `1.3M` / `13.9M` peak VRAM drop to `1,977 MiB` / `2,161 MiB` (13.9M also faster on all 3 seeds: `38.9 → 38.1 s` mean; peak bin lower in both sessions: −8% and −41% across two measurement sessions).
- **CUDA graph capture-error safety (`meridian.py`):** Initialize `s_cap = None` before both `cuda_graph_ref` and `cuda_graph` capture `try:` blocks and wait on `s_cap` inside `except RuntimeError:` so GPU fits without optional `cuda-bindings` fall back cleanly to eager mode without `UnboundLocalError`.
- **Cosine scale-invariance test (`tests/test_metrics_anndata.py`):** Added exact 0-ulp power-of-2 scaling (`R^2 > 0.999999` on CPU) and `n_epochs = 50` (`R^2 > 0.9999`) checks alongside `n_epochs = 90` (`R^2 > 0.995` for non-power-of-2 `float32` scales whose 1-bit `5.96e-8` input rounding shifts seed 42 to `0.99886` on CPU / `0.9956–1.0000` on CUDA; 4/5 seeds stay `> 0.9995`). `tests/test_meridian.py` remains untouched (`0` diff bytes vs. 0.12.0).
- **Docs and constants:** Documented all `_population.py` constants and corrected the 0.12.0 `N = 16,384` crossover timing host label (`H200 → H100`). Note `_incremental._warm_relax_reference` intentionally stays on `pop_state = None`.
- **Open constant cliffs remaining:** 3 (`_incremental.py:608-609`, `meridian.py:344,346,419`, `geodesic.py:36`).

## 0.12.0 — 2026-12-20

Major GPU speed, memory, and resolution upgrade with zero new dataset-specific tuning knobs.

### Changed
- **Peak GPU VRAM cut 2–3×:** Bounded `ivf_knn` CUDA query chunking to a 256 MiB buffer (`[256, 4096]`, multiple of 256) and freed `d2` after `topk`; freed dead intermediates in `calibrate_hybrid_affinities` with in-place `p_gauss` scaling; capped `geodesic.py` CUDA batch budget to `min(free_vram // 8, 64 MiB)` (1.3M mouse brain: 6,555 → 2,229 MiB; 13.9M atlas: 6,766 → 2,459 MiB; 71-dataset mean: 0.694 → 0.391 GB, mean-of-max 3.936 → 2.325 GB, worst seed 4.849 → 2.325 GB).
- **Fused CUDA kernels and graphed box refresh:** Added 2D-tiled shared-memory `exact_cauchy_repulsion_2d_cuda` (`128×128` blocks, zero N×N matrix), column-major coalesced `lmc_grad_bal_cuda(..., b_col=True)` with tiled landmarks, tile-level float→double accumulation, and 64-bit offsets, fused 2-pass `patch_grad_2d_cuda`, two contiguous `torch.topk` calls in `robust_quantile_bounds` (when `k_lo2 <= 2048`), and a second CUDA graph (`cuda_graph_ref`) for steady-state `refresh_box=True` epochs sharing `g_pool` with `cuda_graph`.
- **Higher default resolution and exact repulsion crossover:** Raised tiled exact CUDA 2D Cauchy repulsion crossover from N ≤ 3,072 to N ≤ 16,384 (keeping PyTorch GEMM fallback strictly at N ≤ 3,072), changed default `grid_size` to `None`, resolving to `1024` on CUDA (removing the `256`-cell cap) and `256` (`N <= 16,384`) / `512` (`N > 16,384`) on CPU (preserving 0.11.0 CPU speed and bit-identity; frozen-reference `partial_fit` resolves `None` to 512 on CPU as in 0.11.0; explicit `grid_size = K` — including 512 in saved 0.11.0 checkpoints — is always honored). Added pre-loop `has_exact_cuda` guard in `_run_optimization`.
- **71-dataset benchmark:** Overall #1/15 rank improved 3.8763 → 3.8390 (3-seed 3.9256 vs. AnchorMap 4.2669), winning 7/7 ranking metrics by mean rank (including `knn10` 0.4784 vs. 0.4765); median wall time dropped 35.7% (0.425 → 0.274 s), mean wall time dropped 20.0% (0.527 → 0.422 s).
- **Test and docs polish:** Strengthened `test_smacof_cpu_null_mode_truncated_and_matches_cuda_rule` to `n = 384, seed = 3, uniform(10, 110)` (verified to fail on pre-fix `63bd5286`) plus direct one-step residual `< 1e-6` after 400 steps; added `tests/test_v012_perf_parity.py` (6 parity/resolution/guard tests; 157/157 pytest passed); documented `256 MiB`, `64 MiB`, `k_lo2 <= 2048`, `N <= 16,384`, `grid_size = 1024`, `cuda_graph_ref`, and the 80-step SMACOF sweep in `docs/design-constants.md`.
- **Open constant cliffs remaining:** 3 (`_incremental.py:608-609`, `meridian.py:319,321,375`, `geodesic.py:36`).

## 0.11.0 — 2026-12-20

Focused release delivering seed-independent, dimension-aware geodesic unrolling (with device-batched, zero-fixed-D smaller-side `eigvalsh` and sparse patch counts, cutting 71-dataset mean wall time by 10.7% vs. 0.10.1), joint `partial_fit` support for unrolling sheets, empty `(N, 0)` latent handling, and two kernel bug fixes. Keeps 0.10.1's exact global-Z repulsion, `grid_size = 512`, and Phase-B `c_tail = 0.010` untouched (outputs are bit-identical to 0.10.1 on warm-cache single-thread CPU whenever `alpha_geo = 0`).

### Changed
- **Dimension-aware, turn-splitting geodesic unrolling (`geodesic.py`, `meridian.py`, `_incremental.py`):** Splits Euclidean Voronoi patches into within-patch mutual-kNN connected components (`sz_pt >= 4`) when `X` is supplied so a single patch cannot straddle disconnected turns; computes out-of-2D-plane thickness as the geometric mean `sqrt(e_thick_X * e_thick_centroid)`; requires median component degree `>= MIN_SHEET_MEDIAN_DEG` (`4.0`, 0/10 false triggers on nested 3D rings and trefoil knot vs. 3/10 and 10/10 in 0.10.1); symmetrizes the pairwise `T_mat` blend (`0.5 * (alpha_i + alpha_j)`); and passes orientation-averaged anchor distances `_D_z0` (without radial inflation) solely to initialize multi-component `Z0` while keeping cross-component distances strictly ambient Euclidean. Note: when `alpha_geo == 0`, `geodesic_diag_` now omits the all-zero `alpha_patch` array (nothing in `src/` reads it there).
- **Geodesic compute acceleration (`geodesic.py`):** Added cached Numba path-halving union-find `_uf_roots` (min-index roots matching SciPy CC order; cold compile 608.9 ms once per install, 146.2 ms disk-cache load per process, 0.0065 ms warm), sparse CSR mutual-edge counts, topological early exit before centroid/thickness work, lazy `X` transfer and lazy `D_amb`, zero-fixed-D smaller-side batched `float64` patch thickness (`D × D` covariance when `n_p >= D`, zero-padded `n_p × n_p` Gram when `n_p < D`, chunked against `free_vram // 8` on CUDA or 128 MiB on CPU with strict `st_r >= 1` / `* 16` headroom and single-patch host fallback), batched smaller-side centroid thickness, and CUDA `float64` classical MDS + SMACOF (10-step convergence sync). Cuts 71-dataset mean wall time by 10.7% vs. 0.10.1 (`0.5775 → 0.5156 s`, faster on 54/71 datasets by median).
- **Joint `partial_fit(freeze_reference=False)` (`_incremental.py`):** Adopts split patches, strips private `_split_centroids`, `_split_assign`, and `_D_z0` keys before saving `geodesic_diag_`, and uses the same symmetric `alpha_pair` blend as `fit()`.
- **Empty `(N, 0)` latent handling (`meridian.py`, `anndata.py`):** Dense and sparse CSR inputs with zero features emit a `UserWarning`, set `has_latent_structure_ = False`, and return an empty `(N, 0)` float32 embedding with no invented layout (instead of raising `ValueError`). Preserved across `transform`, `transform_with_diagnostics`, `partial_fit`, `save`/`load`, and `embed_anndata`.
- **Objective unchanged from 0.10.1:** Row-normalized 2D repulsion was tested and deferred to future research; 0.11.0 retains 0.10.1's exact global-Z repulsion, `grid_size = 512`, and `c_tail = 0.010`.

### Fixed
- Widened spectral offset arithmetic in `rfft_spec_2d` (`_opt_cuda.py`) to 64-bit to prevent overflow on very large grids (`G > 13,300`).
- Checked the return value of `cic_gather_2d_cuda` (`primitives.py`) before skipping the PyTorch fallback and removed unreachable `z_raw_buf` allocation lines.
- Replaced the `|miss| × M × D` 3D broadcast during fragment reattachment in `geodesic.py` with chunked Gram distances.
- Fixed the 5:1 tall Swiss roll failure (0/10 to 10/10 seeds, 0.9936–0.9992), curved-manifold seed bifurcations (6/12 to 12/12 on the frozen evaluator; 16/40 to 40/40 across 10 seeds each on the four curved manifolds), and the fixed-fixture `two_rolls_blobs` seed-3 collapse (0.2771 to 0.9654).

- Fixed pre-existing CPU `_smacof` Laplacian pseudoinverse null-mode amplification by truncating at `rcond=1e-12, hermitian=True` (matching the CUDA branch; eliminates non-monotone stress spikes on CPU), and kept CPU covariance-side patch thickness on the single-patch BLAS `pc.T @ pc` path (4-thread CPU geodesic: `roll_60k_x_100` `0.184 s`, `roll_40k_x_200` `0.279 s`).

### Added
- `tests/test_v011_core.py` (6 tests; all 6 fail CPU-only on 0.10.1; all existing 0.10.1 tests unchanged; 151/151 passing): linked 1D-rings (CPU+CUDA) + 5:1 tall Swiss roll guard, dense/sparse `(N, 0)` empty-latent tests, joint `partial_fit(freeze_reference=False)` on unrolling standard and 5:1 tall rolls, batched-vs-fallback (`_batch_budget=0`) parity across `D_out`, `_D_z0`, `alpha_patch`, `_split_assign`, and CPU `float32` `smacof_Z` (single- and two-component fixtures), and strict covariance memory-budget test (`n_p >= D`).
- `docs/meridian-v011-three-shells.png`: side-by-side illustration of `three_parallel_shells_50d_15k` (0.10.1 coiled vs. 0.11.0 unrolled).
- Refreshed the 71-dataset benchmark table in `README.md` with 3-seed interleaved NVIDIA H200 runs of 0.10.1, 0.11.0, and AnchorMap 0.2.0.
- Recorded the 0.5×/1×/2× Kish landmark-bound sweep (`0.7207 / 0.7420 / 0.7490` in `3.88 / 4.00 / 3.97 s`) and memory-bounded geodesic batching budget in `docs/design-constants.md`.

### Known issues and open constant cliffs
- **Three parallel shells centroid ordering:** Unrolled sheets bend around neighboring small groups (`G3`–`G5`), moving `three_parallel_shells_50d_15k` centroid Spearman from 0.968 to 0.861 and 12-dataset mean centroid Spearman from 0.8675 to 0.8577 (see README figure).
- **Heavily noisy Swiss roll (`noise1.0`):** Point-level thickness raises `e_thick` (`0.1623 → 0.2714` on seed 0), keeping `noise1.0` coiled (`0.6599 → 0.2797` s0, `0.6442 → 0.3117` s1, both alpha 0.0 on s2).
- **Megascale pile-ups:** Unchanged from 0.10.1; projection-stage placement (`project_atlas` / `ood.py`) is the 0.12.0 target.
- **Open constant cliffs remaining:** **3** — (1) `src/meridian/_incremental.py:605-606` (`[cap // 10, cap // 2]` quota clamp), (2) `src/meridian/meridian.py:300,302,344` (Phase-B `c_tail = 0.010`), and (3) `src/meridian/geodesic.py:36` (`MIN_SHEET_MEDIAN_DEG = 4.0`).

## 0.10.1 — 2026-12-20

Patch release withdrawing the 2D Cartesian density cap and geodesic unrolling changes introduced in 0.10.0 while retaining the fused 2D FFT/gather CUDA kernels, mass-weighted landmark correlation, and integer distance guard.

### Withdrawn (reverted to 0.9.2)
- **2D Cartesian density cap (`primitives.py`, `megascale.py`, `meridian.py`, `_opt_cuda.py`, `_incremental.py`):** Removed `_binomial_smooth_2d`, `_density_cap_field_2d`, `density_cap_step_2d`, `stream_density_cap_2d`, the merged 2-octave density-cap CUDA kernels, `reuse_rho=True`, the `cap_weight` coupling to `n_polish_epochs`, and the `exact_small` disable on `N <= 3,072` (restoring exact pairwise repulsion for `N <= 3,072` in Phase B). The fixed Cartesian grid cap imprinted a four-fold lattice pattern on clustered layouts separated by voids (0.1418 mean vs. 0.0514 in 0.9.2 on a 14.3M-cell atlas; 0.1433 vs. 0.0686 on 2M 16-cluster Gaussian blobs), inflated thin filaments into axis-aligned striped bands, and flattened high-dimensional density contrast.
- **Geodesic triangle rescue and orientation-averaged cross-component metric (`geodesic.py`):** Reverted verbatim to 0.9.2. Triangle edge rescue let closed 1D loops pass the neighbor-count check and trigger `alpha_geo > 0` as flat 2D sheets, and the orientation-averaged cross-component metric collapsed nested rings onto a shared center (`centroid_spearman` 1.000 to 0.500 on 3D linked rings) and degraded centroid ordering across separate objects (mean 0.8661 to 0.8048 across 12 labeled datasets).

### Retained from 0.10.0
- **Mass-weighted global correlation (CPU and GPU):** Weighted `B_tgt` ranks/moments, Kish-scaled landmark count (64–256) on weighted megascale atlases, and `w_row` support in `lmc_grad_bal_cuda` and `lmc_grad_bal_cpu`.
- **Fused 2D FFT/gather CUDA kernels:** `rfft_spec_2d_cuda`, `cic_gather_2d_z_cuda`, batched row-major `rfft2`, and in-place steady-state buffers (`grad_att_buf`, `y_lm_buf`), making 0.10.1 faster than both 0.9.2 (0.024–0.054 s) and 0.10.0 (0.018–0.045 s) on all 8 standard direct-path datasets.
- **Masked integer distance guard:** Automatic float32 cast in `calibrate_local_affinities` and `calibrate_hybrid_affinities`.

### Added
- **Withdrawal, 1D-ring, and structureless-input tests (`tests/test_density_cap.py`):** Withdrawal guard asserting density-cap entry points are absent, deterministic 1D-ring triangle-rescue guard (plus 10k 3-ring CUDA check; both fail on 0.10.0), and a unit-scale (N = 8,000–12,000) structureless-input smoke guard with positive synthetic lattice and stripe controls (the 0.10.0 G = 1024 imprint at 2M–14.3M scale is checked by the release-gate metrics file).

### Known issues and open constant cliffs
- Megascale projection pile-ups and the bent `two_rolls+blobs` case return to 0.9.2 levels and are targeted at their root causes in 0.11.0.
- Pre-existing binary `alpha_geo` seed flips (6/12 curved seed runs) and 5:1 tall Swiss roll failure remain open for 0.11.0.
- Open constant cliffs remaining (from the v0.9.1 constant-cliff sweep): **1** (`src/meridian/_incremental.py:596-597`, `[cap // 10, cap // 2]` quota clamp in bounded `_partial_fit_joint`, pending persisted Horvitz–Thompson weights and checkpoint schema versioning). Note: the Kish landmark bounds (`64` and `256` at `meridian.py:1047`, retained from 0.10.0) are queued for perturbation-sweep classification in 0.11.0.


## 0.10.0 — 2026-12-19
- Added a compactly supported, C1-smooth 2D excess-density cap (`_density_cap_field_2d` in `primitives.py`, `p = u^2 / (1 + u)` with `u = max(0, log(B(rho) / m_max))` and outlier-immune in-box grid covariance) applied via forward-backward proximal splitting in Phase B with continuous octave (mipmap) blending across power-of-2 grid strides (eliminating the ~15% cluster-radius step across grid-doubling thresholds; +0.8% at N = 8,192 and +0.3% at N = 16,384, below seed spread) and `align_corners=False` pixel-center prolongation.
- Added self-stopping, semi-implicit tethered 2D excess-density relaxation (`stream_density_cap_2d` in `megascale.py`) before local chart refinement (skipped when `n_polish_epochs=0`), converging to `Y* = Y_0 - sigma^2 * high_dim * grad_y p(Y*)` with tether radius equal to the `k`-neighbor 2D atlas disk, contraction-rate-derived default step cap `max(256, ceil(log(1 / tol_cell) / log1p(alpha)))`, and a GPU-resident fast path with chunked streaming fallback. Online `transform()` remains O(1) per cell with zero reference drift and zero extra stored model bytes.
- Added optional `w_row` weighting to `lmc_grad_bal_cuda` and Numba `lmc_grad_bal_cpu` (keeping weighted CPU atlases on the compiled O(1)-memory kernel), weighted `B_tgt` ranks/moments for `sample_weights`, and Kish effective-sample-size landmark scaling (64–256, capped at N) with uniform sampling over the density-tempered atlas.
- Updated `geodesic.py` to retain triangle-supported weak mutual corner edges while dropping unsupported cross-layer bridges, and replaced cross-component ambient distances for developable sheets with the symmetric linear-in-`a` orientation-averaged distance (`unroll_battery --extended`: 92/102, 0/24 control false triggers, `two_rolls+blobs` >= 0.991 across seeds 0–2).
- Added fused 2-octave CUDA density-cap kernels (`density_cap_apply_2d_cuda` with zero-excess early exit and `rho_pad` reuse of the start-of-epoch repulsion mesh density, one sub-step before the Jacobs update; CPU re-deposits), fused spectral multiply (`rfft_spec_2d_cuda`), Parseval-scaled gather (`cic_gather_2d_z_cuda`), batched row-major `rfft2`, float32 BLAS triangle-support matmul in `geodesic.py`, in-place gradient addition, and a `0 < tol_cell < 1` guard in `stream_density_cap_2d`.
- Cast non-floating `knn_dists` to float32 in `calibrate_local_affinities` and `calibrate_hybrid_affinities` so masked integer distance inputs do not fail; measured net 1-epoch displacement on Phase-B self-stopping checks when the 2D density cap is active.

## 0.9.2 — 2026-12-19
- Replaced linear affinity bisection and `-1e9` sentinel in `primitives.py` with span-normalized log-space bisection, overflow-safe `d2_rel`, and `-inf` masking (scale invariance `<= 7.5e-9` across `1e-30..1e35`).
- Replaced fixed `0.01 * min(deg_u, deg_v)` geodesic conductance floor in `geodesic.py` with the constant-free inverse-Simpson effective-face floor `deg_u / k_eff_u^2` (`unroll_battery`: `86/102 -> 91/102`, `0` lost).
- Aligned frozen `partial_fit` self-stop tolerance in `_incremental.py` from `2e-3` to `5e-4` (matching `_run_optimization`), closing the novel-class clearance cliff.

## v0.9.1 — 2026-12-18

- Fixed `float32` sparse column-sum accumulation drift in `preprocess_fit_stats` using chunked `float64` `bincount` (`scipy >= 1.10` safe; #6, @birnayt).
- Prevented `float32` overflow and directional ranking loss on extreme finite OOD `transform()` queries using a unified `finfo` `eps^-1/2` cutoff and per-row fallbacks, keeping in-range CUDA/CPU queries bit-identical and peak VRAM unchanged (#7, @birnayt).

## v0.9.0 (2026-12-17)

- 2.03x faster median GPU fit on the 71-dataset suite (`1.085 s -> 0.535 s`, faster on 64/71 datasets; `#1` overall rank `3.909`, local rank `4.232 -> 4.194`) via steady-state Phase-B CUDA graphs with thread-local per-device anchored memory pools (flat `1,178 MiB` reserved VRAM across repeated fits), fused `bary_reduce_cuda`, and cached 2D/3D kernel spectra.
- Added Chan/Welford bounded-chunk Euclidean stats, Hájek-normalized Horvitz–Thompson atlas weights, exact expected CIC diagonal self-energy subtraction (`-0.59%` weighted 2D error), dual `k x k` kernel-ridge MLS + Cauchy-IRLS OOD placement (`108x` smaller 1D jump, `38.5x` lower MAE), and exact disconnected-graph `B_mask` masking (`2.78 -> 6.19` separation).
- Added 24-step log-space bisection for dense hybrid affinity, `int64` indexing + `float64` variance in `lmc_stats`/`jacobs_step`, and `torch.cuda.device(dev)` multi-GPU guards.
- Kept default `sqrt(D) / log1p(sqrt(D/med))` macro patch target (reverted experimental uniform `d`-ball quantile target after 3D high-D blob collapse and disc compression).

## v0.8.0 — 2026-12-16

Universal scale and canonical upgrade.

### Scale

- **Native sparse CSR above `atlas_size`.** `fit()` and `transform()` stream sparse CSR chunks through atlas selection, projection and local chart refinement instead of refusing. Verified on 300,000 × 2,000 sparse CSR with 30M nonzeros: 12.28 s, 3.88 GB peak VRAM, 6.07 GB peak RSS.
- **Wide dense data.** Triple float64 host/GPU centering copies were replaced by bounded chunked normalization (50,000 × 10,000 dense in 8.01 s at 7.94 GB peak VRAM), with `D`-aware batching in `refine()` and `transform()`.
- **Full-corpus atlas streaming.** Removed the 1.5M `atlas_size` crash: `_choose_atlas_with_indices` selects 1,600,000 atlas rows from 2M × 32 in 0.42 s. CUDA kernel row, edge and landmark offsets are now `int64`.

### Method

- **Per-chart local intrinsic dimension.** Each 512-point chart estimates its own intrinsic dimension from its exact within-chart k-NN distances. This sets the kernel exponent `nu_c = 1 + w_iso_c` and the polish budget `round(8 + 12 * w_iso_c)`, identically for direct and megascale fits.
- **Dimensionless self-stopping.** Phase B stops when `rms(vel) / rms(Y) < 5e-4`.
- **Leaner mesoscale shell.** Tightened from 6k to 4k neighbors (33% fewer edges).
- **Continuous geodesic scaffold.** A Procrustes-aligned SMACOF homotopy weighted by `alpha_geo`, identical to classical MDS at `alpha_geo = 0`.
- **Unit-scale-invariant precomputed input.** Precomputed graph distances are normalized by their median finite neighbor distance `d_scale` (Spearman > 0.9999 across 1e-8 to 1e6 unit rescaling). Unreachable inter-component pairs are excluded from point-to-landmark target standardization.
- **One optimization engine.** `fit()` and joint `partial_fit()` share `_run_optimization`. Silent no-op constructor arguments (`delta_res`, `alpha_dens`, `macro_loss`) were removed.

### Speed

- **CPU charts.** A float64 `pow` bottleneck in `_r_pow_m1_cpu` became vectorized float32 `exp((nu - 1) * log(r))`, and deterministic CPU chart batching rose from 4 to 16 charts per call (40.0 ms for 4 charts and 85.7 ms for 16 charts, 5.36 ms per chart at `nu = 1.0625`).
- **Compiled `d >= 4` CPU kernel** (Numba).

### Results

- Overall 15-method rank on AnchorMap's 71-dataset suite improves from 4.001 (v0.7.0) to 3.881 (#1); warm GPU median time drops from 1.03 s to 0.94 s.

## v0.7.1

- Connected queries in `transform()` and megascale projection now stay at their nearest local mode with no shared-vector displacement, removing 1D smears on high-dimensional out-of-distribution clouds. OOD diagnostics are unchanged (MNIST OOD AUROC 0.9016, exact 0.0 reference drift).

## v0.7.0

- #1 overall of 15 methods on AnchorMap's 71-dataset suite (mean rank 4.001).
- Outlier FFT grid collapse fixed on all five heavy-tailed datasets.
- Native 3D (Mammoth) and exact 0.0-drift `transform()`.

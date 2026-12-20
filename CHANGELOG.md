# Changelog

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

All notable changes to MERIDIAN (`meridian-embed`). Benchmarks for each release are in the [README](README.md).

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

# MERIDIAN

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![CI](https://github.com/openevidence/meridian/actions/workflows/ci.yml/badge.svg)](https://github.com/openevidence/meridian/actions/workflows/ci.yml)

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

**MERIDIAN** (`meridian-embed`) is a manifold embedding library for single-cell and tabular data with zero dataset-specific tuning knobs. It keeps local neighborhoods and global geometry intact in the same layout, unrolls curved manifolds without distorting flat clouds, and supports zero-drift out-of-sample projection and streaming updates from small tables up to multi-million-cell atlases.

![Four panels comparing MERIDIAN with other embedding methods. A: highest mean local neighbor recall (0.36) and global distance correlation (0.87) of eight methods. B: least CPU memory (420 MiB) and second-fastest fit (18.8 s) of seven. C: 4.7 to 5.5 times less total memory on a GPU. D: fastest, least memory and highest recall on 1.3M cells.](docs/meridian-benchmarks.png)

*Benchmarks across twenty unseen real datasets on matched hardware and a 1.3M-cell mouse brain atlas. In panel A, MERIDIAN leads the runner-up by 0.04 neighbor recall (95% CI 0.03–0.05) and 0.03 distance Spearman (0.02–0.04), paired over the twenty datasets. AnchorMap fits faster on CPU at 2.3× the memory, and cuML UMAP is faster on repeat small-dataset GPU fits; TorchDR UMAP (79 s, 8.4 GiB) is omitted from panel C. Measured on MERIDIAN 0.27 (same embedding algorithm as the current release).*

## Install

```bash
# CPU (NumPy, SciPy, Numba; compiled Linux x86-64 kernels bundled)
pip install meridian-embed

# NVIDIA Ampere or newer on Linux (adds cuFFT; no PyTorch or runtime compiler required)
pip install "meridian-embed[cuda]"
```

## Quick Start

```python
from meridian import MERIDIAN

# Fit dense arrays, sparse CSR matrices, AnnData objects, or local/HTTP .pbx files
model = MERIDIAN().fit(X)
coords = model.embedding_

# Project new observations without moving the reference map, with calibrated novelty scores
result = model.transform_with_diagnostics(X_new)
new_coords, novelty = result["Y"], result["novelty"]

# Stream additional batches into an existing embedding
model.partial_fit(X_more)
all_coords = model.embedding_
```

For Scanpy and AnnData workflows, use the drop-in helper without adding hard dependencies:

```python
from meridian import embed_anndata

embed_anndata(adata, use_rep="X_pca")  # writes adata.obsm["X_meridian"]
```

## Why MERIDIAN

- **Local and global structure together:** Leads UMAP, openTSNE, PaCMAP, TriMap, PHATE, and AnchorMap on both local neighbor preservation and global distance order across unseen real datasets, with zero dataset-specific hyperparameter tuning.
- **Curved manifolds without false unrolling:** Detects genuine intrinsic curvature (such as rolled sheets) and lays them flat while leaving flat or Gaussian clouds intact across structureless null controls.
- **Zero-drift out-of-sample projection and novelty scoring:** Maps unseen cells onto a frozen reference without moving reference points, and calibrates out-of-distribution novelty strictly from local neighborhood isolation so diffuse or rare subpopulations are not falsely flagged.
- **Light and fast on both CPU and GPU:** Uses no PyTorch. Compiled CPU kernels run deterministically across thread counts using the lowest peak memory of any nonlinear method tested, while native GPU kernels use 4.7–5.5× less total memory (host RAM plus GPU VRAM) than cuML UMAP or AnchorMap GPU and embed 1.3M cells directly in under five seconds on one H100.
- **Direct biological data support:** Accepts NumPy arrays, sparse CSR matrices, `AnnData` objects, and zero-dependency `.pbx` v1 files (local or over HTTP/HTTPS) directly across `fit()`, `transform()`, `partial_fit()`, and `embed_anndata()`.

## How It Works

MERIDIAN builds a scale-invariant neighborhood graph from the input data, tests whether local neighborhoods lie on an intrinsically curved surface before choosing geodesic versus ambient distances, and lays out every observation directly under a two-grid Cauchy field coupled to multi-scale distance order. New observations are placed through regularized local tangent charts anchored on their nearest reference neighbors, keeping the reference embedding untouched while preserving order even for far out-of-distribution inputs.

## Limitations and Trade-Offs

- **Repeat small-dataset speed:** On 8-thread CPUs, AnchorMap fits slightly faster on average while using 2.3× more memory; on repeat small-dataset GPU fits, cuML UMAP is faster on average while using 4.8× more total memory. MERIDIAN leads both on average cold-start GPU time and on million-cell GPU atlases.
- **Host-backed GPU streaming:** When an atlas exceeds GPU memory, MERIDIAN streams rows from host RAM to preserve full-row neighbor quality at the cost of higher host memory and wall time than landmark subsampling.
- **Fixed design constants:** MERIDIAN has zero dataset-specific tuning knobs and documents its nine fixed internal design constants openly in [`docs/design-constants.md`](docs/design-constants.md).

## Documentation and History

- **Paper:** [`paper/MERIDIAN.pdf`](paper/MERIDIAN.pdf)
- **Full release history & versioned benchmarks:** [`CHANGELOG.md`](CHANGELOG.md)
- **Design constants audit:** [`docs/design-constants.md`](docs/design-constants.md)
- **Citation:** [`CITATION.cff`](CITATION.cff)

## License

MIT — Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

# Changelog

## 0.1.0

Initial public release of QU-bounds for Python 3.12 and later.

### Added

- Add adaptive prediction intervals to precomputed QSAR regression predictions.
  An auxiliary model estimates the error scale for each compound from its molecular fingerprint.
- Generate conformal prediction sets from class probabilities or hard labels.
  For ordered classes, QU-bounds can learn how far predicted labels tend to be from observed labels.
- Compare calibration and test scores, measure empirical coverage, and examine
  how interval widths and prediction set sizes relate to applicability domain indices.
- Reuse molecular fingerprints through an in-memory or file-backed SQLite cache.
- Run regression and classification tutorials from the source repository with
  the `tutorial` extra. The repository also includes pipelines for processing VEGA predictions.

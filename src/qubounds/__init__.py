"""qubounds — adaptive conformal prediction for QSAR.

Reference implementation of the model-agnostic conformal framework from
"Beyond Heuristics: a model-agnostic framework for uncertainty
quantification in QSAR via adaptive conformal prediction"
(Jeliazkova et al., Chem. Res. Toxicol. 2026, 39(7):1357-1376).

Public entry points (model-agnostic: qubounds consumes precomputed
predictions, it does not run VEGA):

- qubounds.mapie_regression.train_conformal_regression / predict_conformal
- qubounds.mapie_class_proba.train_conformal_classifier_proba / predict_conformal_classifier_proba
- qubounds.mapie_class_lac (hard-label NCM pseudo-probability LAC sets)
- qubounds.mapie_diagnostic (exchangeability tests, coverage sweeps, AD correlation)
"""

from importlib import metadata as _metadata

try:
    __version__ = _metadata.version("qubounds")
except _metadata.PackageNotFoundError:
    __version__ = "0+unknown"

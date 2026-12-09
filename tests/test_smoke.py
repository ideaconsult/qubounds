"""Smoke tests for the qubounds public API.

Deliberately tiny and hermetic: synthetic data, in-memory ECFP cache
(init_cache(None) -> sqlite :memory:), no network, no Zenodo/VEGA files.
These pin the public API shape and guard against accidental breakage of
the documented entry points.
"""

import numpy as np
import pandas as pd

import qubounds


def test_version():
    assert isinstance(qubounds.__version__, str)
    assert qubounds.__version__.count(".") >= 1


BASE_SMILES = [
    "CCO", "CCC", "CCCO", "CCCCO", "c1ccccc1O", "CC(N)C(=O)O",
    "CC(C)Cc1ccc(cc1)C(C)C", "CC1=CCCCC1", "OCC1COCCO1", "CC(=O)OC",
    "c1ccc2ccccc2c1", "CCN(CC)CC", "OCc1ccccc1", "CC(C)O", "C1CCOC1",
    "ClC(Cl)(Cl)Cl", "CO", "CC=O", "OC(=O)CC(O)(CC(=O)O)C(=O)O", "Cc1ccccc1",
]


def _make_df(n, seed):
    rng = np.random.default_rng(seed)
    smiles = [BASE_SMILES[i % len(BASE_SMILES)] for i in range(n)]
    # deterministic signal per row index + noise; SMILES repeat, so use index
    idx = np.arange(n, dtype=float)
    y = 2.0 + 0.5 * np.sin(idx / 3.0) + 0.05 * (idx % 7)
    y = y + rng.normal(0, 0.05, n)
    pred = y + rng.normal(0, 0.10, n)
    return pd.DataFrame(
        {
            "Smiles": smiles,
            "ID": [f"SMOKE_{i:04d}" for i in range(n)],
            "Exp": y,
            "Pred": pred,
            # production semantics (tasks/mapie.py): residuals are ABSOLUTE
            # |Exp - Pred| — the sigma model regresses the error scale.
            "residuals": np.abs(y - pred),
            "ADI": rng.uniform(0, 1, n),
        }
    )


def test_conformal_regression_end_to_end(tmp_path):
    """Train an adaptive conformal regressor and predict intervals.

    Mirrors the real pipeline shape (train on Exp/Pred/residuals, calibrate,
    then predict with {tag}_lower/{tag}_upper columns and an empirical
    coverage metric) on synthetic data.
    """
    from qubounds.mapie_regression import (
        train_conformal_regression,
        predict_conformal,
    )

    df_train = _make_df(80, seed=1)
    df_cal = _make_df(60, seed=2)
    df_test = _make_df(40, seed=3)

    model_path = tmp_path / "smoke_conformal.pkl"
    train_conformal_regression(
        df_train,
        "Exp",
        df_cal,
        sheet_name="Smoke",
        experimental_tag_test="Exp",
        predicted_tag_test="Pred",
        cache_path=None,
        alpha=0.1,
        output_model_path=str(model_path),
        ncm="knnecfp",
    )
    assert model_path.exists()

    results, metrics, _saved = predict_conformal(
        df_test,
        pred_column="Pred",
        true_column="Exp",
        model_path=str(model_path),
        tag="Pred",
        split="Test",
    )

    assert results is not None
    assert len(results) == len(df_test)
    for col in ("Pred_lower", "Pred_upper", "Pred_sigma", "Interval_Width"):
        assert col in results.columns, f"missing column {col}"
    # intervals well-formed
    assert (results["Pred_upper"] >= results["Pred_lower"]).all()
    # sigma positive (guarded)
    assert (results["Pred_sigma"] > 0).all()
    # adaptive: widths are not all identical
    assert results["Interval_Width"].nunique() > 1
    # coverage metric present and plausible for a well-behaved synthetic set
    cov = metrics["Empirical coverage"]
    assert cov is not None and 0.5 <= cov <= 1.0

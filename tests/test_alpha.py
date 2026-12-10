"""q-hat must depend on the trained alpha.

Regression test for a silent correctness bug: predict_conformal fell back to
alpha=0.1 (90%) whenever the saved MAPIE object lacked a public
confidence_level attribute — which is the case for MAPIE >= 1.x
SplitConformalRegressor. The result: identical intervals for every requested
confidence level, while the training call believed it had calibrated at the
requested alpha.
"""

import numpy as np
import pandas as pd
import pytest

from qubounds.mapie_regression import (
    predict_conformal,
    train_conformal_regression,
)

BASE_SMILES = [
    "CCO", "CCC", "CCCO", "CCCCO", "c1ccccc1O", "CC(N)C(=O)O",
    "CC(C)Cc1ccc(cc1)C(C)C", "CC1=CCCCC1", "OCC1COCCO1", "CC(=O)OC",
    "c1ccc2ccccc2c1", "CCN(CC)CC", "OCc1ccccc1", "CC(C)O", "C1CCOC1",
    "ClC(Cl)(Cl)Cl", "CO", "CC=O", "OC(=O)CC(O)(CC(=O)O)C(=O)O", "Cc1ccccc1",
]


def _make_df(n, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(n, dtype=float)
    y = 2.0 + 0.5 * np.sin(idx / 3.0) + 0.05 * (idx % 7) + rng.normal(0, 0.05, n)
    pred = y + rng.normal(0, 0.10, n)
    return pd.DataFrame(
        {
            "Smiles": [BASE_SMILES[i % len(BASE_SMILES)] for i in range(n)],
            "ID": [f"ALPHA_{i:04d}" for i in range(n)],
            "Exp": y,
            "Pred": pred,
            "residuals": np.abs(y - pred),
            "ADI": rng.uniform(0, 1, n),
        }
    )


def test_qhat_and_widths_depend_on_trained_alpha(tmp_path):
    df_train = _make_df(80, seed=11)
    df_cal = _make_df(60, seed=12)
    df_test = _make_df(40, seed=13)

    qhats, widths = {}, {}
    for alpha in (0.2, 0.05):
        model_path = str(tmp_path / f"m_{alpha}.pkl")
        train_conformal_regression(
            df_train, "Exp", df_cal,
            sheet_name="AlphaTest",
            cache_path=str(tmp_path / "ecfp_cache.db"),
            alpha=alpha,
            output_model_path=model_path,
        )
        results, metrics, _saved = predict_conformal(
            df_test, pred_column="Pred", true_column="Exp",
            model_path=model_path, tag="Pred", split="Test",
        )
        assert results is not None
        qhats[alpha] = metrics["exch_q_cal"]
        widths[alpha] = metrics["Average Interval Width"]
        # manual intervals must use the SAME alpha the model was trained at:
        # width == 2 * q(alpha) * sigma, averaged over the test set
        expected_width = float(
            (2 * qhats[alpha] * results["Pred_sigma"].clip(lower=1e-6)).mean()
        )
        assert widths[alpha] == pytest.approx(expected_width, rel=1e-6)

    assert qhats[0.2] > 0 and qhats[0.05] > 0
    assert qhats[0.05] > qhats[0.2], (
        f"95% bound must be wider than 80% bound, got q(0.05)={qhats[0.05]} "
        f"q(0.2)={qhats[0.2]} — identical values mean the alpha wiring regressed"
    )
    assert widths[0.05] > widths[0.2], "average interval width must grow with confidence"

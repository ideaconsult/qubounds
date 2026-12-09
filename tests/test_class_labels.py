"""Hard-label conformal classification with STRING class labels.

Regression test: predict_conformal_classifier_hard_chunked crashed with
`ValueError: invalid literal for int() with base 10: 'inactive'` because
the Prediction_Set column formatter assumed numeric class labels. String
labels ('active'/'inactive' — the common QSAR case) must work end to end
and round-trip through the stringified Prediction_Set column.
"""

import ast
import pickle

import numpy as np
import pandas as pd

from qubounds.mapie_class_lac import (
    predict_conformal_classifier_hard_chunked,
    train_conformal_classifier_hard,
)

BASE_SMILES = [
    "CCO", "CCC", "CCCO", "CCCCO", "c1ccccc1O", "CC(N)C(=O)O",
    "CC(C)Cc1ccc(cc1)C(C)C", "CC1=CCCCC1", "OCC1COCCO1", "CC(=O)OC",
    "c1ccc2ccccc2c1", "CCN(CC)CC", "OCc1ccccc1", "CC(C)O", "C1CCOC1",
    "ClC(Cl)(Cl)Cl", "CO", "CC=O", "OC(=O)CC(O)(CC(=O)O)C(=O)O", "Cc1ccccc1",
]
CLASSES = ["inactive", "active"]


def _make_df(n, seed):
    rng = np.random.default_rng(seed)
    labels = np.array([CLASSES[i % 2 if rng.random() < 0.7 else (i + 1) % 2]
                       for i in range(n)])
    # deterministic ~20% hard-prediction errors so NCM sees distances {0, 1}
    pred = labels.copy()
    flip = np.arange(n) % 5 == 0
    pred[flip] = [CLASSES[1 - CLASSES.index(l)] for l in pred[flip]]
    return pd.DataFrame(
        {
            "Smiles": [BASE_SMILES[i % len(BASE_SMILES)] for i in range(n)],
            "ID": [f"LBL_{i:04d}" for i in range(n)],
            "Exp": labels,
            "Pred": pred,
        }
    )


def test_string_class_labels_end_to_end(tmp_path):
    df_train = _make_df(80, seed=21)
    df_cal = _make_df(60, seed=22)
    df_test = _make_df(40, seed=23)

    model_path = str(tmp_path / "cls.pkl")
    train_conformal_classifier_hard(
        df_train, "Exp", "Pred", df_cal,
        cache_path=str(tmp_path / "ecfp.db"),
        alpha=0.1,
        output_model_path=model_path,
        class_order=CLASSES,
    )
    with open(model_path, "rb") as f:
        saved = pickle.load(f)
    assert saved["mapie"] is not None, saved.get("error")

    results, metrics, _ = predict_conformal_classifier_hard_chunked(
        df_test, pred_column="Pred", true_column="Exp",
        saved_model=saved, tag="Pred", split="Test",
    )
    assert results is not None

    # Prediction_Set must parse back to the original STRING labels
    sets = [ast.literal_eval(s) for s in results["Prediction_Set"]]
    assert all(isinstance(c, str) for s in sets for c in s)
    assert all(set(s) <= set(CLASSES) for s in sets)
    # non-randomized LAC may emit EMPTY sets on easy examples — sizes must
    # simply be self-consistent with the Set_Size column (>= 0)
    assert all(len(s) == int(sz) for s, sz in zip(sets, results["Set_Size"]))
    assert metrics["Empirical Coverage"] is not None
    assert metrics["Empirical Coverage"] > 0.5

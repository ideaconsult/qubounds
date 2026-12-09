"""Determinism regression tests (frozen-artifact guarantee).

qubounds-evidence publishes byte-reproducible artifacts; every fitted
component therefore has to be seeded and every cache path has to return
identical dtypes on hit and miss. These tests fail on the unseeded code:
`crfecfp` was a RandomForestClassifier without random_state (fresh OS
entropy per fit -> drifting q-hat/coverage between builds), and
smiles_to_ecfp_cached returned int64 on cache-miss vs int8 on cache-hit.
"""

import numpy as np
import pytest

from qubounds.mapie_diagnostic import make_sigma_model

# factory branches whose estimators consume RNG
RNG_BRANCHES = ["rfecfp", "gbecfp", "rlgbmecfp", "clgbmecfp", "cgbecfp",
                "ogbecfp", "chgbecfp", "crfecfp", "cmlpecfp", "omlpecfp"]
LGBM_BRANCHES = {"rlgbmecfp", "clgbmecfp"}


@pytest.mark.parametrize("ncm", RNG_BRANCHES)
def test_rng_branches_are_seeded(ncm):
    try:
        model = make_sigma_model(ncm)
    except Exception as exc:  # optional deps (e.g. lightgbm) not installed
        pytest.skip(f"{ncm} unavailable: {exc}")
    params = model.get_params()
    assert params.get("random_state") == 42, (
        f"{ncm}: estimator consumes RNG and must be seeded (random_state=42)")
    if ncm in LGBM_BRANCHES:
        assert params.get("deterministic") is True, (
            f"{ncm}: LightGBM needs deterministic=True for thread-stable fits")
        assert params.get("force_row_wise") is True, (
            f"{ncm}: LightGBM needs force_row_wise=True alongside deterministic")


def test_crfecfp_fit_is_reproducible():
    """Two independent fits on identical data must give identical
    probabilities — the property the frozen-artifact build relies on."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(200, 64)).astype(float)
    y = (X[:, :8].sum(axis=1) > 4).astype(int)
    p1 = make_sigma_model("crfecfp").fit(X, y).predict_proba(X)
    p2 = make_sigma_model("crfecfp").fit(X, y).predict_proba(X)
    assert np.array_equal(p1, p2), (
        "crfecfp fits are not reproducible — is random_state set?")


def test_ecfp_cache_hit_miss_agree(tmp_path):
    import qubounds.descriptors.ecfp as ecfp_mod
    from qubounds.descriptors.ecfp import init_cache, smiles_to_ecfp_cached

    if ecfp_mod._cached_conn is not None:
        ecfp_mod._cached_conn.close()
        ecfp_mod._cached_conn = None
    ecfp_mod._cached_path = None
    try:
        init_cache(None)
        smi = "CCN(CC)CC"
        miss = smiles_to_ecfp_cached(smi)   # computes and caches
        hit = smiles_to_ecfp_cached(smi)    # reads back from sqlite
        assert np.array_equal(miss, hit)
        assert miss.dtype == hit.dtype == np.int8, (
            f"cache hit/miss dtype mismatch: {miss.dtype} vs {hit.dtype}")
    finally:
        if ecfp_mod._cached_conn is not None:
            ecfp_mod._cached_conn.close()
            ecfp_mod._cached_conn = None


def test_init_cache_reconnects_on_path_change(tmp_path):
    """The singleton must NOT keep serving the previous database when a
    different path is requested (cross-model cache contamination)."""
    import qubounds.descriptors.ecfp as ecfp_mod
    from qubounds.descriptors.ecfp import init_cache

    if ecfp_mod._cached_conn is not None:
        ecfp_mod._cached_conn.close()
        ecfp_mod._cached_conn = None
    ecfp_mod._cached_path = None
    try:
        db1 = tmp_path / "one.db"
        db2 = tmp_path / "two.db"
        c1 = init_cache(str(db1))
        assert ecfp_mod._cached_path == str(db1)
        c2 = init_cache(str(db2))
        assert c2 is not c1, "init_cache must reconnect when the path changes"
        assert ecfp_mod._cached_path == str(db2)
    finally:
        if ecfp_mod._cached_conn is not None:
            ecfp_mod._cached_conn.close()
            ecfp_mod._cached_conn = None

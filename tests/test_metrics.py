"""Unit tests for unified evaluation metrics, Steiger's z-test, and consistency checks."""

import numpy as np
import pytest

from carsa.metrics import (
    bootstrap_metric_diff,
    evaluate_price_and_affect,
    steiger_z_test,
    verify_metric_consistency,
)


def test_metric_consistency_catches_contradiction():
    y_true = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    y_pred = np.array([0.11, 0.19, 0.31, 0.39, 0.52, 0.58])
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    true_mse = float(np.mean((y_true - y_pred) ** 2))

    # True MSE passes
    verify_metric_consistency(y_true, y_pred, r, true_mse)

    # Fabricated 10x MSE (like Fig 7 vs Fig 8 bug) raises AssertionError
    with pytest.raises(AssertionError):
        verify_metric_consistency(y_true, y_pred, r, true_mse * 10.0)


def test_steiger_z_detects_superior_model():
    rng = np.random.default_rng(0)
    y = rng.uniform(0.05, 0.95, size=200)
    pred_good = np.clip(y + rng.normal(0, 0.03, size=200), 0.01, 0.99)
    pred_weak = np.clip(y + rng.normal(0, 0.15, size=200), 0.01, 0.99)

    res = steiger_z_test(y, pred_good, pred_weak)
    assert res["z_stat"] > 5.0
    assert res["p_value"] < 1e-6
    assert res["r_a"] > res["r_b"]


def test_evaluate_price_and_affect_and_bootstrap():
    rng = np.random.default_rng(1)
    hp = rng.dirichlet(np.ones(6) * 3.0, size=24)
    mp_good = np.clip(hp + rng.normal(0, 0.015, size=hp.shape), 1e-4, None)
    mp_good = mp_good / mp_good.sum(axis=-1, keepdims=True)
    mp_weak = np.clip(hp + rng.normal(0, 0.09, size=hp.shape), 1e-4, None)
    mp_weak = mp_weak / mp_weak.sum(axis=-1, keepdims=True)
    ha = rng.uniform(0.1, 0.9, size=24)
    ma = np.clip(ha + rng.normal(0, 0.04, size=24), 0.01, 0.99)

    rep_good = evaluate_price_and_affect(hp, mp_good, ha, ma, n_params=10, n_effective_trials_per_cond=30)
    rep_weak = evaluate_price_and_affect(hp, mp_weak, ha, ma, n_params=10, n_effective_trials_per_cond=30)

    assert rep_good.price_r > rep_weak.price_r
    assert rep_good.price_jsd < rep_weak.price_jsd
    assert rep_good.bic < rep_weak.bic

    diff = bootstrap_metric_diff(hp, mp_good, mp_weak, metric="jsd", n_boot=300)
    assert diff["mean_diff"] < 0.0
    assert diff["ci95_high"] < 0.0

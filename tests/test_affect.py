"""Unit tests for Weber-Fechner affect curve and Beta-MLE recovery."""

import numpy as np

from carsa.affect import (
    evaluate_affect_heldout_grid,
    fit_affect_beta_mle,
    weber_fechner_affect_np,
)


def test_beta_mle_parameter_recovery():
    rng = np.random.default_rng(123)
    grid = np.array([50, 100, 200, 500, 1000, 5000], dtype=float)
    s_obs = np.repeat(grid, 30)
    true_theta, true_beta, true_phi = 250.0, 2.6, 25.0
    mu = weber_fechner_affect_np(s_obs, true_theta, true_beta)
    y_obs = rng.beta(mu * true_phi, (1.0 - mu) * true_phi)

    fit = fit_affect_beta_mle(s_obs, y_obs)
    assert fit.success
    assert abs(fit.theta - true_theta) / true_theta < 0.12
    assert abs(fit.beta - true_beta) / true_beta < 0.15
    assert np.isfinite(fit.log_likelihood)
    assert np.isfinite(fit.bic)


def test_weber_fechner_monotonicity_and_midpoint():
    prices = [50, 100, 200, 500, 1000]
    probs = weber_fechner_affect_np(prices, theta=200.0, beta=2.5)
    assert np.all(np.diff(probs) > 0)
    assert np.isclose(probs[2], 0.5, atol=1e-6)


def test_heldout_grid_cv_runs_cleanly():
    rng = np.random.default_rng(7)
    grid = np.array([50, 100, 200, 500, 1000, 5000], dtype=float)
    s_obs = np.repeat(grid, 20)
    mu = weber_fechner_affect_np(s_obs, theta=300.0, beta=2.4)
    y_obs = rng.beta(mu * 20.0, (1.0 - mu) * 20.0)

    cv = evaluate_affect_heldout_grid(s_obs, y_obs)
    assert cv["weber_fechner_cv_rmse"] < cv["empirical_interp_cv_rmse"]

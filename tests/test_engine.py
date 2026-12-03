"""Unit tests for the differentiable PyTorch CaRSA engine & Kao (2014) invariants."""

import numpy as np
import torch

from carsa.engine import CaRSAModel


def _log_logistic_affect(prices: list[float], theta: float, beta: float) -> np.ndarray:
    p = np.asarray(prices, dtype=float)
    return 1.0 / (1.0 + np.exp(-beta * (np.log(p) - np.log(theta))))


def _movie_fixture():
    prices = [50, 51, 100, 101, 500, 501, 1000, 1001, 5000, 5001, 10000, 10001]
    bins = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    is_round = [True, False] * 6
    p_s = np.array([0.15, 0.15, 0.30, 0.30, 0.03, 0.03, 0.015, 0.015, 0.004, 0.004, 0.001, 0.001])
    p_s = p_s / p_s.sum()
    return prices, bins, is_round, p_s


def test_normalization_and_shapes():
    prices, bins, is_round, p_s = _movie_fixture()
    p_a = _log_logistic_affect(prices, theta=150.0, beta=2.2)
    model = CaRSAModel(prices, bins, is_round, alpha=2.5, cost_sharp=1.0)
    out = model.infer_l1_numpy(p_s, p_a)

    assert out["joint"].shape == (12, 12, 2)
    assert out["price_posterior"].shape == (12, 12)
    assert out["affect_posterior"].shape == (12,)
    assert np.allclose(out["joint"].sum(axis=(1, 2)), 1.0, atol=1e-7)
    assert np.allclose(out["price_posterior"].sum(axis=-1), 1.0, atol=1e-7)
    assert np.allclose(out["qud_posterior"].sum(axis=-1), 1.0, atol=1e-7)


def test_hyperbole_and_pragmatic_halo():
    prices, bins, is_round, p_s = _movie_fixture()
    p_a = _log_logistic_affect(prices, theta=100.0, beta=2.2)
    model = CaRSAModel(prices, bins, is_round, alpha=2.5, cost_sharp=1.2)
    out = model.infer_l1_numpy(p_s, p_a)

    # Hyperbole pull-back on u = 10000: expected price far below 10000, affect very high
    u_hyp = prices.index(10000)
    exp_price = float(np.sum(np.asarray(prices) * out["price_posterior"][u_hyp]))
    assert exp_price < 2000.0
    assert out["affect_posterior"][u_hyp] > 0.85

    # Pragmatic halo: sharp utterance 101 concentrates more probability on exact u than round 100
    u_round = prices.index(100)
    u_sharp = prices.index(101)
    assert out["price_posterior"][u_sharp, u_sharp] > out["price_posterior"][u_round, u_round]


def test_impossibility_of_thesis_fig4_paradox_under_static_ps():
    """Verify mathematical audit finding: with static movie-ticket P_S peaking at 100,
    hearing u=1000 CANNOT yield posterior peak at s=5000 (understatement paradox).
    """
    prices, bins, is_round, p_s = _movie_fixture()
    p_a_affluent = _log_logistic_affect(prices, theta=500.0, beta=3.0)
    model = CaRSAModel(prices, bins, is_round, alpha=2.5, cost_sharp=1.2)
    out = model.infer_l1_numpy(p_s, p_a_affluent)

    u_1000 = prices.index(1000)
    post = out["price_posterior"][u_1000]
    s_5000 = prices.index(5000)
    s_1000 = prices.index(1000)
    assert post[s_5000] < 0.10, "Under static P_S, s=5000 cannot dominate u=1000!"
    assert post[s_1000] > post[s_5000]


def test_context_threshold_shift_direction():
    """Raising theta_c (c_low -> c_high) shifts expected interpreted price upward on hyperbole."""
    prices, bins, is_round, p_s = _movie_fixture()
    p_a_low = _log_logistic_affect(prices, theta=80.0, beta=2.2)
    p_a_high = _log_logistic_affect(prices, theta=500.0, beta=2.8)
    model = CaRSAModel(prices, bins, is_round, alpha=2.5, cost_sharp=1.2)

    out_low = model.infer_l1_numpy(p_s, p_a_low)
    out_high = model.infer_l1_numpy(p_s, p_a_high)

    u_1000 = prices.index(1000)
    e_low = float(np.sum(np.asarray(prices) * out_low["price_posterior"][u_1000]))
    e_high = float(np.sum(np.asarray(prices) * out_high["price_posterior"][u_1000]))
    assert e_high > e_low
    assert out_low["affect_posterior"][u_1000] > out_high["affect_posterior"][u_1000]


def test_differentiable_gradient_flow():
    """Ensure finite, non-zero gradients flow cleanly through L0 -> S1 -> L1."""
    prices, bins, is_round, p_s = _movie_fixture()
    p_a = _log_logistic_affect(prices, theta=150.0, beta=2.2)
    model = CaRSAModel(prices, bins, is_round, alpha=2.0, cost_sharp=1.0, learn_qud_prior=True)

    out = model.forward(p_s, p_a)
    loss = -torch.log(out["price_posterior"][6, 2] + 1e-9) - torch.log(out["affect_posterior"][6] + 1e-9)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

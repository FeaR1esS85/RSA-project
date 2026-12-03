"""Weber-Fechner log-logistic affective modulation and Beta-MLE estimation.

Replaces the erroneous OLS-as-MLE formulation from the initial thesis draft with
exact Beta regression maximum likelihood estimation, multi-start optimization,
Bootstrap confidence intervals, and out-of-grid cross-validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class AffectFitResult:
    """Parameters and goodness-of-fit diagnostics from Beta-MLE."""

    theta: float
    beta: float
    phi: float
    log_likelihood: float
    n_obs: int
    aic: float
    bic: float
    success: bool


def weber_fechner_affect_np(
    prices: np.ndarray | list[float],
    theta: float,
    beta: float,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute P_A(a = expensive | s, c) = sigmoid(beta * (ln(s) - ln(theta)))."""
    p = np.asarray(prices, dtype=float)
    if np.any(p <= 0):
        raise ValueError("All prices must be strictly positive for log-logistic scaling.")
    if theta <= 0 or beta <= 0:
        raise ValueError("theta and beta must be strictly positive.")
    logits = beta * (np.log(p) - np.log(theta))
    probs = expit(logits)
    return np.clip(probs, eps, 1.0 - eps)


def weber_fechner_affect_torch(
    prices: torch.Tensor,
    theta: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Differentiable PyTorch Weber-Fechner log-logistic curve."""
    logits = beta * (torch.log(prices) - torch.log(theta))
    probs = torch.sigmoid(logits)
    return torch.clamp(probs, eps, 1.0 - eps)


def fit_affect_beta_mle(
    prices_obs: np.ndarray | list[float],
    ratings_obs: np.ndarray | list[float],
    eps: float = 1e-3,
) -> AffectFitResult:
    """Fit (theta, beta, phi) to continuous [0, 1] affect ratings via Beta-MLE.

    Model:
        y_j ~ Beta(mu_j * phi, (1 - mu_j) * phi)
        mu_j = sigmoid(beta * (ln(s_j) - ln(theta)))

    Uses multi-start L-BFGS-B in unconstrained log-parameter space to avoid
    poor local optima and enforce theta > 0, beta > 0, phi > 0.
    """
    s = np.asarray(prices_obs, dtype=float)
    y_raw = np.asarray(ratings_obs, dtype=float)
    if len(s) != len(y_raw) or len(s) < 3:
        raise ValueError("Need at least 3 paired (price, rating) observations.")
    if np.any(s <= 0):
        raise ValueError("Observed prices must be strictly positive.")

    # Smithson & Verkuilen (2006)-style boundary compression keeps Beta logpdf finite
    y = np.clip(y_raw, eps, 1.0 - eps)
    log_s = np.log(s)

    def neg_log_likelihood(params: np.ndarray) -> float:
        log_theta, log_beta, log_phi = params
        if not (-20.0 < log_theta < 20.0 and -6.0 < log_beta < 6.0 and -6.0 < log_phi < 10.0):
            return 1e12
        theta = np.exp(log_theta)
        beta = np.exp(log_beta)
        phi = np.exp(log_phi)
        mu = np.clip(expit(beta * (log_s - np.log(theta))), 1e-5, 1.0 - 1e-5)
        a_param = mu * phi
        b_param = (1.0 - mu) * phi
        ll = np.sum(beta_dist.logpdf(y, a_param, b_param))
        return float(-ll) if np.isfinite(ll) else 1e12

    # Multi-start grid across quantiles of log-price and slopes
    q25, q50, q75 = np.quantile(s, [0.25, 0.50, 0.75])
    starts = [
        [np.log(q50), np.log(1.5), np.log(12.0)],
        [np.log(q25), np.log(2.5), np.log(15.0)],
        [np.log(q75), np.log(2.5), np.log(15.0)],
        [np.log(q50), np.log(4.0), np.log(25.0)],
    ]

    best_res = None
    for init in starts:
        res = minimize(neg_log_likelihood, init, method="L-BFGS-B")
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    assert best_res is not None
    theta_hat, beta_hat, phi_hat = np.exp(best_res.x)
    ll = float(-best_res.fun)
    n_obs = int(len(y))
    k_params = 3  # theta, beta, phi
    aic = float(2 * k_params - 2 * ll)
    bic = float(k_params * np.log(n_obs) - 2 * ll)

    return AffectFitResult(
        theta=float(theta_hat),
        beta=float(beta_hat),
        phi=float(phi_hat),
        log_likelihood=ll,
        n_obs=n_obs,
        aic=aic,
        bic=bic,
        success=bool(best_res.success),
    )


def bootstrap_affect_mle(
    prices_obs: np.ndarray | list[float],
    ratings_obs: np.ndarray | list[float],
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute 95% percentile Bootstrap confidence intervals for theta and beta."""
    s = np.asarray(prices_obs, dtype=float)
    y = np.asarray(ratings_obs, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(s)

    thetas: list[float] = []
    betas: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        fit = fit_affect_beta_mle(s[idx], y[idx])
        if fit.success:
            thetas.append(fit.theta)
            betas.append(fit.beta)

    if len(thetas) < 10:
        raise RuntimeError("Too few successful bootstrap fits for affect MLE.")

    return {
        "theta_ci95": (float(np.percentile(thetas, 2.5)), float(np.percentile(thetas, 97.5))),
        "beta_ci95": (float(np.percentile(betas, 2.5)), float(np.percentile(betas, 97.5))),
    }


def evaluate_affect_heldout_grid(
    prices_obs: np.ndarray | list[float],
    ratings_obs: np.ndarray | list[float],
) -> dict[str, float]:
    """Leave-one-price-tier-out CV comparing Weber-Fechner vs. empirical interpolation.

    Groups paired round/sharp prices (within 5% relative distance, e.g. 100 & 101)
    into a single held-out tier to prevent trivial round/sharp twin leakage.
    Directly tests RQ2: whether the parametric Weber-Fechner curve generalizes
    better to unseen price tiers than non-parametric empirical lookup.
    """
    s = np.asarray(prices_obs, dtype=float)
    y = np.asarray(ratings_obs, dtype=float)
    unique_prices = np.sort(np.unique(s))

    # Cluster prices into distinct tiers (round + sharp twins held out together)
    tiers: list[list[float]] = []
    for p in unique_prices:
        if not tiers or abs(np.log(p) - np.log(tiers[-1][0])) > 0.05:
            tiers.append([float(p)])
        else:
            tiers[-1].append(float(p))

    if len(tiers) < 4:
        raise ValueError("Need at least 4 distinct price tiers for held-out grid CV.")

    wf_sq_err: list[float] = []
    interp_sq_err: list[float] = []

    for held_tier in tiers:
        test_mask = np.isin(s, held_tier)
        train_mask = ~test_mask
        s_tr, y_tr = s[train_mask], y[train_mask]
        fit = fit_affect_beta_mle(s_tr, y_tr)

        tr_prices = np.sort(np.unique(s_tr))
        tr_means = np.array([np.mean(y_tr[s_tr == p]) for p in tr_prices])

        for held_price in held_tier:
            y_te_mean = float(np.mean(y[s == held_price]))
            wf_pred = float(weber_fechner_affect_np([held_price], fit.theta, fit.beta)[0])
            wf_sq_err.append((y_te_mean - wf_pred) ** 2)

            interp_pred = float(np.interp(np.log(held_price), np.log(tr_prices), tr_means))
            interp_sq_err.append((y_te_mean - interp_pred) ** 2)

    return {
        "weber_fechner_cv_mse": float(np.mean(wf_sq_err)),
        "weber_fechner_cv_rmse": float(np.sqrt(np.mean(wf_sq_err))),
        "empirical_interp_cv_mse": float(np.mean(interp_sq_err)),
        "empirical_interp_cv_rmse": float(np.sqrt(np.mean(interp_sq_err))),
    }

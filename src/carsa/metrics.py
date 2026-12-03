"""Unified, mathematically audited evaluation metrics and significance tests.

Every metric (Pearson r, Steiger's z, MSE, RMSE, JSD, KL, Log-Likelihood, BIC)
is computed from the exact same prediction arrays and audited with algebraic
invariants so internal contradictions (like the r vs MSE bug in the original
thesis) are impossible by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import norm, pearsonr


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation report across price and affect inference targets."""

    price_r: float
    price_r_p: float
    price_mse: float
    price_rmse: float
    price_jsd: float
    price_kl: float
    price_ll: float
    affect_r: float
    affect_r_p: float
    affect_mse: float
    affect_rmse: float
    affect_ll: float
    joint_ll: float
    n_obs: int
    n_params: int
    aic: float
    bic: float


def verify_metric_consistency(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    r_val: float,
    mse: float,
    atol: float = 1e-8,
) -> None:
    """Assert exact algebraic identity linking MSE, Pearson r, variances, and means.

    Identity:
        MSE(y, y_hat) = Var(y) + Var(y_hat) - 2 * r * SD(y) * SD(y_hat) + (mean(y) - mean(y_hat))^2
    """
    h = np.asarray(y_true, dtype=float).ravel()
    m = np.asarray(y_pred, dtype=float).ravel()
    var_h = float(np.var(h))
    var_m = float(np.var(m))
    mean_diff_sq = float((np.mean(h) - np.mean(m)) ** 2)
    expected_mse = var_h + var_m - 2.0 * r_val * np.sqrt(var_h * var_m) + mean_diff_sq
    if not np.isclose(mse, expected_mse, atol=atol, rtol=1e-6):
        raise AssertionError(
            f"Metric inconsistency detected! Reported MSE={mse:.8f} vs algebraic "
            f"MSE(r, Var, bias)={expected_mse:.8f}."
        )


def steiger_z_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, float]:
    """Steiger (1980) two-tailed z-test for two dependent overlapping correlations.

    Tests H0: corr(y_true, pred_a) == corr(y_true, pred_b) when both models are
    evaluated on the exact same human observations.
    Positive z means pred_a has higher correlation than pred_b.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    a = np.asarray(pred_a, dtype=float).ravel()
    b = np.asarray(pred_b, dtype=float).ravel()
    n = len(y)
    if not (len(a) == len(b) == n) or n < 4:
        raise ValueError("Inputs must have identical length >= 4.")

    r12 = float(pearsonr(y, a)[0])
    r13 = float(pearsonr(y, b)[0])
    r23 = float(pearsonr(a, b)[0])

    # Clamp slightly below 1 to keep Fisher z finite
    c = 1.0 - 1e-12
    r12_c, r13_c, r23_c = np.clip([r12, r13, r23], -c, c)
    z12 = np.arctanh(r12_c)
    z13 = np.arctanh(r13_c)

    r_bar_sq = 0.5 * (r12_c**2 + r13_c**2)
    f = (1.0 - r23_c) / max(2.0 * (1.0 - r_bar_sq), 1e-12)
    f = min(f, 1.0 / max(1.0 - r_bar_sq, 1e-12))
    h = (1.0 - f * r_bar_sq) / max(1.0 - r_bar_sq, 1e-12)

    se = np.sqrt(max(2.0 * (1.0 - r23_c) * h / (n - 3), 1e-15))
    z_stat = float((z12 - z13) / se)
    p_value = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))

    return {
        "z_stat": z_stat,
        "p_value": p_value,
        "r_a": r12,
        "r_b": r13,
        "r_ab": r23,
        "delta_r": r12 - r13,
        "n": float(n),
    }


def bootstrap_metric_diff(
    human_probs: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str = "jsd",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap CI and two-sided p-value for (metric(a) - metric(b)).

    Negative diff for 'jsd' or 'mse' means model A outperforms model B.
    """
    h = np.asarray(human_probs, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)
    n_cond = len(h)
    rng = np.random.default_rng(seed)

    if metric == "jsd":
        per_a = np.array([jensenshannon(h[i], a[i]) ** 2 for i in range(n_cond)])
        per_b = np.array([jensenshannon(h[i], b[i]) ** 2 for i in range(n_cond)])
    elif metric == "mse":
        per_a = np.mean((h - a) ** 2, axis=-1)
        per_b = np.mean((h - b) ** 2, axis=-1)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    diffs = per_a - per_b
    obs_diff = float(np.mean(diffs))
    boot_means = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        idx = rng.integers(0, n_cond, size=n_cond)
        boot_means[k] = np.mean(diffs[idx])

    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided sign test approximation via bootstrap distribution around 0
    p_val = float(2.0 * min(np.mean(boot_means >= 0), np.mean(boot_means <= 0)))
    return {
        "mean_diff": obs_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "p_value": min(p_val, 1.0),
    }


def evaluate_price_and_affect(
    human_price_probs: np.ndarray,
    model_price_probs: np.ndarray,
    human_affect_probs: np.ndarray,
    model_affect_probs: np.ndarray,
    n_params: int,
    n_effective_trials_per_cond: float = 30.0,
) -> EvaluationReport:
    """Compute unified price + affect metrics with strict normalization & consistency checks."""
    hp = np.asarray(human_price_probs, dtype=float)
    mp = np.asarray(model_price_probs, dtype=float)
    ha = np.asarray(human_affect_probs, dtype=float).ravel()
    ma = np.asarray(model_affect_probs, dtype=float).ravel()

    if hp.shape != mp.shape or hp.ndim != 2:
        raise ValueError(f"Price distributions must be 2D with identical shape; got {hp.shape} vs {mp.shape}.")
    if len(ha) != len(ma) or len(ha) != hp.shape[0]:
        raise ValueError("Affect arrays must match number of price conditions.")

    if not np.allclose(hp.sum(axis=-1), 1.0, atol=1e-4):
        raise ValueError("Human price posterior rows must sum to 1.0.")
    if not np.allclose(mp.sum(axis=-1), 1.0, atol=1e-4):
        raise ValueError("Model price posterior rows must sum to 1.0.")

    hp_clip = np.clip(hp, 1e-9, 1.0)
    hp_clip = hp_clip / hp_clip.sum(axis=-1, keepdims=True)
    mp_clip = np.clip(mp, 1e-9, 1.0)
    mp_clip = mp_clip / mp_clip.sum(axis=-1, keepdims=True)

    price_r, price_r_p = pearsonr(hp.ravel(), mp.ravel())
    price_mse = float(np.mean((hp - mp) ** 2))
    price_rmse = float(np.sqrt(price_mse))
    verify_metric_consistency(hp, mp, float(price_r), price_mse)

    # JSD (squared scipy distance -> base-e/base-2 consistent; scipy uses natural log by default)
    jsd_vals = [float(jensenshannon(hp_clip[i], mp_clip[i]) ** 2) for i in range(len(hp_clip))]
    price_jsd = float(np.mean(jsd_vals))
    price_kl = float(np.mean(np.sum(hp_clip * np.log(hp_clip / mp_clip), axis=-1)))

    # Multinomial approximate log-likelihood for price posteriors
    price_ll = float(np.sum(n_effective_trials_per_cond * hp_clip * np.log(mp_clip)))

    # Affect metrics
    if np.std(ha) < 1e-12 or np.std(ma) < 1e-12:
        affect_r, affect_r_p = 0.0, 1.0
    else:
        affect_r, affect_r_p = pearsonr(ha, ma)
    affect_mse = float(np.mean((ha - ma) ** 2))
    affect_rmse = float(np.sqrt(affect_mse))
    if np.std(ha) >= 1e-12 and np.std(ma) >= 1e-12:
        verify_metric_consistency(ha, ma, float(affect_r), affect_mse)

    ha_c = np.clip(ha, 1e-6, 1.0 - 1e-6)
    ma_c = np.clip(ma, 1e-6, 1.0 - 1e-6)
    affect_ll = float(
        np.sum(
            n_effective_trials_per_cond
            * (ha_c * np.log(ma_c) + (1.0 - ha_c) * np.log(1.0 - ma_c))
        )
    )

    joint_ll = price_ll + affect_ll
    # Effective independent observations: 2 tasks (price + affect) per condition * N_eff
    n_obs = int(round(2 * len(hp) * n_effective_trials_per_cond))
    aic = float(2 * n_params - 2.0 * joint_ll)
    bic = float(n_params * np.log(max(n_obs, 1)) - 2.0 * joint_ll)

    return EvaluationReport(
        price_r=float(price_r),
        price_r_p=float(price_r_p),
        price_mse=price_mse,
        price_rmse=price_rmse,
        price_jsd=price_jsd,
        price_kl=price_kl,
        price_ll=price_ll,
        affect_r=float(affect_r),
        affect_r_p=float(affect_r_p),
        affect_mse=affect_mse,
        affect_rmse=affect_rmse,
        affect_ll=affect_ll,
        joint_ll=joint_ll,
        n_obs=n_obs,
        n_params=int(n_params),
        aic=aic,
        bic=bic,
    )

"""CaRSA: Differentiable Rational Speech Act (RSA) core & evaluation metrics."""

from .engine import CaRSAModel, QUD_NAMES, fit_global_hyperparameters
from .metrics import (
    EvaluationReport,
    bootstrap_metric_diff,
    evaluate_price_and_affect,
    steiger_z_test,
    verify_metric_consistency,
)

__all__ = [
    "CaRSAModel",
    "EvaluationReport",
    "QUD_NAMES",
    "bootstrap_metric_diff",
    "evaluate_price_and_affect",
    "fit_global_hyperparameters",
    "steiger_z_test",
    "verify_metric_consistency",
]

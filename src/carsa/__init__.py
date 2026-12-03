"""CaRSA: Context-Aware Rational Speech Act Framework."""

from .affect import (
    AffectFitResult,
    bootstrap_affect_mle,
    evaluate_affect_heldout_grid,
    fit_affect_beta_mle,
    weber_fechner_affect_np,
    weber_fechner_affect_torch,
)
from .engine import CaRSAModel, QUD_NAMES, fit_global_hyperparameters
from .metrics import (
    EvaluationReport,
    bootstrap_metric_diff,
    evaluate_price_and_affect,
    steiger_z_test,
    verify_metric_consistency,
)

__all__ = [
    "AffectFitResult",
    "CaRSAModel",
    "EvaluationReport",
    "QUD_NAMES",
    "bootstrap_affect_mle",
    "bootstrap_metric_diff",
    "evaluate_affect_heldout_grid",
    "evaluate_price_and_affect",
    "fit_affect_beta_mle",
    "fit_global_hyperparameters",
    "steiger_z_test",
    "verify_metric_consistency",
    "weber_fechner_affect_np",
    "weber_fechner_affect_torch",
]

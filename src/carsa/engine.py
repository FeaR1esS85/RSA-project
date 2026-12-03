"""Differentiable PyTorch CaRSA recursive Bayesian inference engine.

Implements exact Kao et al. (2014) L0 -> S1 -> L1 reasoning extended with
context-conditioned priors P_S(s | c) and P_A(a | s, c), supporting:
  - Baseline RSA   : static P_S(s),     static P_A(a | s)
  - CaRSA-Affect   : static P_S(s),     context P_A(a | s, c)
  - CaRSA-Price    : context P_S(s | c), static P_A(a | s)
  - CaRSA-Full     : context P_S(s | c), context P_A(a | s, c)
  - Optional context-conditioned QUD prior P_G(g | c)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QUD_NAMES: tuple[str, ...] = (
    "exact_price",         # g1: convey exact price s
    "approx_price",        # g2: convey approximate price tier bin(s) (pragmatic halo)
    "affect_only",         # g3: convey speaker affect a only (hyperbole)
    "exact_price_affect",  # g4: convey exact price and affect (s, a)
    "approx_price_affect", # g5: convey approximate price tier and affect (bin(s), a)
)


@dataclass
class ListenerObservation:
    """One condition block for fitting global pragmatic hyperparameters."""

    prices: list[float]
    approx_bins: list[int]
    is_round: list[bool]
    p_s: np.ndarray                    # (S,) normalized price prior
    p_a1: np.ndarray                   # (S,) affect prior P(a=1 | s, c)
    utterance_indices: list[int]       # indices into prices
    human_price_post: np.ndarray       # (M, S) human price posterior
    human_affect_post: np.ndarray      # (M,) human P(a=1 | u, c)
    n_effective_trials: float = 30.0


class CaRSAModel(nn.Module):
    """Differentiable, vectorized Context-Aware Rational Speech Act model."""

    def __init__(
        self,
        prices: list[float] | np.ndarray,
        approx_bins: list[int] | np.ndarray,
        is_round: list[bool] | np.ndarray,
        alpha: float = 2.5,
        cost_round: float = 0.0,
        cost_sharp: float = 1.0,
        listener_lambda: float = 1.0,
        qud_prior: dict[str, float] | None = None,
        learn_qud_prior: bool = False,
        learn_listener_lambda: bool = False,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        self.dtype = dtype

        prices_t = torch.as_tensor(prices, dtype=dtype)
        bins_t = torch.as_tensor(approx_bins, dtype=torch.long)
        round_t = torch.as_tensor(is_round, dtype=torch.bool)
        if not (len(prices_t) == len(bins_t) == len(round_t)):
            raise ValueError("prices, approx_bins, and is_round must have identical length.")
        if alpha <= 0:
            raise ValueError("Rationality parameter alpha must be > 0.")
        if cost_sharp < cost_round:
            raise ValueError("Sharp utterance cost must be >= round utterance cost.")
        if listener_lambda <= 0:
            raise ValueError("Listener scaling exponent listener_lambda must be > 0.")

        self.n_states = int(len(prices_t))
        self.cost_round = float(cost_round)

        self.register_buffer("prices", prices_t)
        self.register_buffer("approx_bins", bins_t)
        self.register_buffer("is_round", round_t)
        self.register_buffer("qud_masks", self._build_qud_masks(prices_t, bins_t, dtype))

        # Unconstrained positive parameterization for gradient optimization
        self.log_alpha = nn.Parameter(torch.tensor(np.log(alpha), dtype=dtype))
        sharp_delta = max(cost_sharp - cost_round, 1e-4)
        self.log_sharp_delta = nn.Parameter(torch.tensor(np.log(sharp_delta), dtype=dtype))

        log_lam = torch.tensor(np.log(listener_lambda), dtype=dtype)
        if learn_listener_lambda:
            self.log_listener_lambda = nn.Parameter(log_lam)
        else:
            self.register_buffer("log_listener_lambda", log_lam)

        if qud_prior is None:
            init_qud = torch.ones(len(QUD_NAMES), dtype=dtype) / len(QUD_NAMES)
        else:
            vals = [float(qud_prior[name]) for name in QUD_NAMES]
            init_qud = torch.tensor(vals, dtype=dtype)
            init_qud = init_qud / init_qud.sum()

        qud_logits = torch.log(torch.clamp(init_qud, min=1e-8))
        if learn_qud_prior:
            self.qud_logits = nn.Parameter(qud_logits)
        else:
            self.register_buffer("qud_logits", qud_logits)

    @staticmethod
    def _build_qud_masks(
        prices: torch.Tensor,
        approx_bins: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Build equivalence indicator tensor mask[g, s, a, s', a'] = I(g(s',a') == g(s,a))."""
        n_s = len(prices)
        s_eq = prices[:, None] == prices[None, :]                 # (S, S)
        b_eq = approx_bins[:, None] == approx_bins[None, :]       # (S, S)
        a_eq = torch.eye(2, dtype=torch.bool)                     # (2, 2)

        masks = torch.zeros((len(QUD_NAMES), n_s, 2, n_s, 2), dtype=dtype)
        masks[0] = s_eq[:, None, :, None].to(dtype)               # exact_price
        masks[1] = b_eq[:, None, :, None].to(dtype)               # approx_price
        masks[2] = a_eq[None, :, None, :].to(dtype)               # affect_only
        masks[3] = (s_eq[:, None, :, None] & a_eq[None, :, None, :]).to(dtype)
        masks[4] = (b_eq[:, None, :, None] & a_eq[None, :, None, :]).to(dtype)
        return masks

    @property
    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    @property
    def cost_sharp(self) -> torch.Tensor:
        return self.cost_round + torch.exp(self.log_sharp_delta)

    @property
    def utterance_costs(self) -> torch.Tensor:
        round_cost = torch.full((self.n_states,), self.cost_round, dtype=self.dtype)
        sharp_cost = self.cost_sharp.expand(self.n_states)
        return torch.where(self.is_round, round_cost, sharp_cost)

    @property
    def qud_prior(self) -> torch.Tensor:
        return F.softmax(self.qud_logits, dim=-1)

    @property
    def listener_lambda(self) -> torch.Tensor:
        return torch.exp(self.log_listener_lambda)

    def _prepare_priors(
        self,
        p_s: torch.Tensor | np.ndarray,
        p_a1: torch.Tensor | np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ps_t = torch.as_tensor(p_s, dtype=self.dtype)
        pa1_t = torch.as_tensor(p_a1, dtype=self.dtype)
        if ps_t.shape != (self.n_states,) or pa1_t.shape != (self.n_states,):
            raise ValueError(f"Expected prior shape ({self.n_states},), got {ps_t.shape} and {pa1_t.shape}.")
        ps_t = torch.clamp(ps_t, min=1e-9)
        ps_t = ps_t / ps_t.sum()
        pa1_t = torch.clamp(pa1_t, min=1e-6, max=1.0 - 1e-6)
        p_a = torch.stack([1.0 - pa1_t, pa1_t], dim=-1)  # (S, 2)
        return ps_t, p_a

    def compute_l0(self, p_a: torch.Tensor) -> torch.Tensor:
        """Literal listener L0(s', a' | u, c) of shape (U, S, 2).

        Since [[u]](s') = I(s' = u), normalizing I(s' = u) P_S(s'|c) P_A(a'|s',c)
        yields L0(u, u, a') = P_A(a' | u, c) and 0 elsewhere.
        """
        eye = torch.eye(self.n_states, dtype=self.dtype, device=p_a.device)
        return eye[:, :, None] * p_a[None, :, :]

    def compute_s1(self, l0: torch.Tensor) -> torch.Tensor:
        """Pragmatic speaker S1(u | s, a, g, c) of shape (n_quds, S, 2, U)."""
        # prob_qud[g, s, a, u] = sum_{s',a'} L0(s',a'|u,c) * I(g(s',a') == g(s,a))
        prob_qud = torch.einsum("gsaij,uij->gsau", self.qud_masks, l0)

        # Avoid NaN gradients through log(0) by masking zeros before log
        pos_mask = prob_qud > 0.0
        safe_prob = torch.where(pos_mask, prob_qud, torch.ones_like(prob_qud))
        log_info = torch.where(pos_mask, torch.log(safe_prob), torch.full_like(prob_qud, -1e9))

        utility = log_info - self.utterance_costs[None, None, None, :]
        logits = self.alpha * utility
        logits = torch.where(pos_mask, logits, torch.full_like(logits, -1e9))
        s1 = F.softmax(logits, dim=-1)
        return s1

    def forward(
        self,
        p_s: torch.Tensor | np.ndarray,
        p_a1: torch.Tensor | np.ndarray,
        qud_prior_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute full pragmatic listener posteriors L1(s, a | u, c)."""
        p_s_norm, p_a = self._prepare_priors(p_s, p_a1)
        l0 = self.compute_l0(p_a)
        s1 = self.compute_s1(l0)

        q_prior = self.qud_prior if qud_prior_override is None else qud_prior_override
        q_prior = q_prior / q_prior.sum()

        # Joint prior P_S(s|c) * P_A(a|s,c): (S, 2)
        prior_sa = p_s_norm[:, None] * p_a

        # Unnormalized joint over (u, g, s, a): (U, G, S, 2)
        joint_ugsa = torch.einsum("sa,g,gsau->ugsa", prior_sa, q_prior, s1)
        joint_unnorm = joint_ugsa.sum(dim=1)  # (U, S, 2)
        norm_const = torch.clamp(joint_unnorm.sum(dim=(1, 2), keepdim=True), min=1e-15)
        joint_raw = joint_unnorm / norm_const

        # Optional Kao et al. (2014) listener response-scaling exponent lambda
        lam = self.listener_lambda
        if not torch.isclose(lam, torch.tensor(1.0, dtype=self.dtype)):
            joint_scaled = torch.clamp(joint_raw, min=1e-15).pow(lam)
            joint = joint_scaled / torch.clamp(joint_scaled.sum(dim=(1, 2), keepdim=True), min=1e-15)
        else:
            joint = joint_raw

        price_post = joint.sum(dim=-1)       # (U, S)
        affect_post = joint[:, :, 1].sum(dim=-1)  # (U,)
        cond_affect_post = joint[:, :, 1] / torch.clamp(price_post, min=1e-15)  # (U, S) P(a=1 | s, u, c)
        qud_unnorm = joint_ugsa.sum(dim=(2, 3))   # (U, G)
        qud_post = qud_unnorm / torch.clamp(qud_unnorm.sum(dim=-1, keepdim=True), min=1e-15)

        return {
            "joint": joint,
            "joint_raw": joint_raw,
            "price_posterior": price_post,
            "affect_posterior": affect_post,
            "cond_affect_posterior": cond_affect_post,
            "qud_posterior": qud_post,
            "l0": l0,
            "s1": s1,
        }

    @torch.no_grad()
    def infer_l1_numpy(
        self,
        p_s: np.ndarray,
        p_a1: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Convenience inference returning validated NumPy arrays."""
        out = self.forward(p_s, p_a1)
        price_post = out["price_posterior"].cpu().numpy()
        affect_post = out["affect_posterior"].cpu().numpy()
        cond_affect_post = out["cond_affect_posterior"].cpu().numpy()
        joint = out["joint"].cpu().numpy()
        qud_post = out["qud_posterior"].cpu().numpy()

        assert np.allclose(price_post.sum(axis=-1), 1.0, atol=1e-6), "Price posterior must sum to 1."
        assert np.all((affect_post >= 0.0) & (affect_post <= 1.0)), "Affect posterior out of [0, 1]."
        return {
            "joint": joint,
            "price_posterior": price_post,
            "affect_posterior": affect_post,
            "cond_affect_posterior": cond_affect_post,
            "qud_posterior": qud_post,
        }


def fit_global_hyperparameters(
    observations: list[ListenerObservation],
    init_alpha: float = 2.0,
    init_cost_sharp: float = 1.0,
    fit_qud_prior: bool = False,
    lr: float = 0.05,
    steps: int = 250,
    affect_weight: float = 1.0,
) -> dict[str, float | list[float]]:
    """Jointly optimize global pragmatic parameters (alpha, cost_sharp[, P_G])
    across a training set of ListenerObservations by maximizing joint
    Multinomial (price) + Bernoulli (affect) log-likelihood.
    """
    dtype = torch.float64
    log_alpha = nn.Parameter(torch.tensor(np.log(init_alpha), dtype=dtype))
    log_sharp_delta = nn.Parameter(torch.tensor(np.log(max(init_cost_sharp, 1e-3)), dtype=dtype))
    qud_logits = nn.Parameter(torch.zeros(len(QUD_NAMES), dtype=dtype))

    params = [log_alpha, log_sharp_delta]
    if fit_qud_prior:
        params.append(qud_logits)

    optimizer = torch.optim.Adam(params, lr=lr)

    # Pre-instantiate lightweight structural templates per observation
    cached = []
    for obs in observations:
        model = CaRSAModel(
            prices=obs.prices,
            approx_bins=obs.approx_bins,
            is_round=obs.is_round,
            alpha=init_alpha,
            cost_sharp=init_cost_sharp,
            dtype=dtype,
        )
        p_s_t = torch.as_tensor(obs.p_s, dtype=dtype)
        p_a1_t = torch.as_tensor(obs.p_a1, dtype=dtype)
        h_price_t = torch.as_tensor(obs.human_price_post, dtype=dtype)
        h_affect_t = torch.as_tensor(obs.human_affect_post, dtype=dtype)
        u_idx = torch.as_tensor(obs.utterance_indices, dtype=torch.long)
        cached.append((model, p_s_t, p_a1_t, u_idx, h_price_t, h_affect_t, obs.n_effective_trials))

    best_loss = float("inf")
    best_state: dict[str, float | list[float]] = {
        "alpha": init_alpha,
        "cost_sharp": init_cost_sharp,
        "qud_prior": [1.0 / len(QUD_NAMES)] * len(QUD_NAMES),
        "train_nll": float("inf"),
    }

    for _ in range(steps):
        optimizer.zero_grad()
        total_nll = torch.tensor(0.0, dtype=dtype)
        # Keep alpha in cognitively realistic range [0.2, 20.0] and cost_sharp in [0.01, 10.0]
        clamped_log_alpha = torch.clamp(log_alpha, np.log(0.2), np.log(20.0))
        clamped_log_delta = torch.clamp(log_sharp_delta, np.log(0.01), np.log(10.0))
        q_prior = F.softmax(qud_logits, dim=-1) if fit_qud_prior else None

        for model, p_s_t, p_a1_t, u_idx, h_price_t, h_affect_t, n_eff in cached:
            # Share differentiable parameters across items
            model._parameters["log_alpha"] = clamped_log_alpha
            model._parameters["log_sharp_delta"] = clamped_log_delta
            out = model.forward(p_s_t, p_a1_t, qud_prior_override=q_prior)

            pred_p = torch.clamp(out["price_posterior"][u_idx], min=1e-9, max=1.0)
            pred_a = torch.clamp(out["affect_posterior"][u_idx], min=1e-6, max=1.0 - 1e-6)

            price_ll = (n_eff * h_price_t * torch.log(pred_p)).sum()
            affect_ll = (
                n_eff * (h_affect_t * torch.log(pred_a) + (1.0 - h_affect_t) * torch.log(1.0 - pred_a))
            ).sum()
            total_nll = total_nll - (price_ll + affect_weight * affect_ll)

        total_nll.backward()
        optimizer.step()

        loss_val = float(total_nll.item())
        if loss_val < best_loss:
            best_loss = loss_val
            q_list = (
                F.softmax(qud_logits.detach(), dim=-1).cpu().tolist()
                if fit_qud_prior
                else [1.0 / len(QUD_NAMES)] * len(QUD_NAMES)
            )
            best_state = {
                "alpha": float(torch.exp(clamped_log_alpha.detach()).item()),
                "cost_sharp": float(torch.exp(clamped_log_delta.detach()).item()),
                "qud_prior": q_list,
                "train_nll": loss_val,
            }

    return best_state

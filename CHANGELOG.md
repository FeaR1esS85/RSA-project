# Research & Commit Changelog — RSA Project

This changelog records each research stage committed to **`RSA-project`**, progressing from the baseline Rational Speech Act (RSA) engine to Kao et al. (2014) real-data replication and onward to Context-Aware RSA (CaRSA).

---

## `[Stage 2]` Commit `e6c12b5` — Kao et al. (2014, *PNAS*) Real-Data Reproduction
**Commit message:** `feat(kao2014): reproduce Kao et al. (2014) PNAS on real Stanford human data`

### Added
- **Data Fetcher** (`scripts/fetch_kao2014_data.sh`): Downloads original Kao et al. (2014) Stanford human behavioral datasets (`experiment1-normalized.csv`, `experiment2-raw.csv`, `experiment3a-normalized.csv`, `experiment3b-raw.csv`) and official WebPPL predictions (`best_model_preds_humanPriors.csv`) archived in `polina-tsvilodub/number_interpretation`.
- **Weber-Fechner Affective Modulation & Beta-MLE** (`src/carsa/affect.py`, `tests/test_affect.py`): Exact Beta-regression MLE in log-parameter space with multi-start L-BFGS-B, 95% Bootstrap CIs, and leave-one-price-tier-out cross-validation.
- **Real-Data Reproduction Script & Regression Test** (`scripts/00_reproduce_kao2014.py`, `tests/test_kao2014_reproduction.py`): Reproduces Kao et al. (2014) Exp 1a, Exp 1b, Exp 2, and Exp 3b and exports `outputs/tables/kao2014_real_reproduction.json` and 4-panel figure `outputs/figures/kao2014_real_reproduction.{png,pdf}`.

### Key Empirical Results (Real Stanford Human Data)
- **Official WebPPL Cross-Check ($n = 600$ joint posteriors)**: $r = 0.9999$ (`0.999895`), confirming exact mathematical equivalence.
- **Exp 1a Price Posterior ($n = 300$)**: $r = 0.9639$, $\text{RMSE} = 0.0256$, $\text{JSD} = 0.0079$ (Literal $r = 0.942$, Halo $r = 0.962$, Hyperbole $r = 0.941$).
- **Exp 1b Affect Posterior ($n = 30$)**: $r = 0.9481$ (pure Bayesian $\lambda = 1.0$: $r = 0.9737$).
- **Exp 2 Conditional Affect $P(a=1 \mid s, u)$**: Reproduces positive hyperbole-over-literal affect boost (human `+0.0718`, model `+0.0304`, overall $r = 0.6419$).
- **Psychophysical Validation on Real Kao Exp 3b**: 2-parameter Weber-Fechner Beta-MLE fits real human affect priors at $r = 0.9882$ (kettle, $\hat{\theta}=\$62.6$), $r = 0.9981$ (watch, $\hat{\theta}=\$155.1$), and $r = 0.9951$ (laptop, $\hat{\theta}=\$662.2$), and slightly outperforms the 10-point empirical lookup table when plugged into Exp 1 (Price $r = 0.9648$, JSD $= 0.0071$, Affect $r = 0.9631$).

### Verification
- `pytest -v`: **12/12 passed**.

---

## `[Stage 1]` Commit `0d2cb56` — Baseline Differentiable RSA Engine & Audited Metrics
**Commit message:** `feat(rsa): implement differentiable PyTorch RSA engine and audited metrics`

### Added
- **Project Bootstrap**: `.gitignore` (shielding `external/`, raw participant CSVs, and synthetic dry-run outputs) and `pyproject.toml`.
- **Differentiable PyTorch RSA Engine** (`src/carsa/engine.py`, `tests/test_engine.py`): Exact vectorized $L_0 \to S_1 \to L_1$ recursive Bayesian inference with 5 QUD equivalence masks (`exact_price`, `approx_price`, `affect_only`, `exact_price_affect`, `approx_price_affect`), round/sharp utterance costs, rationality parameter $\alpha$, Kao (2014) listener response-scaling exponent $\lambda$, conditional affect posterior $P(a=1 \mid s, u, c)$, QUD posterior diagnostics, and gradient-based hyperparameter optimization.
- **Unified Audited Metrics** (`src/carsa/metrics.py`, `tests/test_metrics.py`): Computes Pearson $r$, Steiger's (1980) dependent-correlation $z$-test, MSE, RMSE, JSD, KL, joint log-likelihood, AIC/BIC, and paired Bootstrap CIs from the exact same prediction arrays, guarded by an algebraic consistency assertion ($\text{MSE} \equiv \text{Var}(y) + \text{Var}(\hat{y}) - 2r\,\text{SD}(y)\,\text{SD}(\hat{y}) + (\bar{y} - \bar{\hat{y}})^2$).

### Verification
- `pytest -v`: **8/8 passed** (including gradient flow, pragmatic halo asymmetry, hyperbole pull-back, and impossibility of understatement paradoxes under static price priors).

---

## Upcoming Planned Stages
- **`[Stage 3]`** `feat(protocol)`: De-confounded CaRSA minimal-pair stimuli, OSF experimental protocol, Latin-square sets, and strict data contracts.
- **`[Stage 4]`** `feat(carsa)`: 5-model LOIO-CV ablation pipeline, automated figure/LaTeX table generation, and Neuro-Symbolic LLM baselines.
- **`[Stage 5]`** `feat(data)` / `feat(results)`: Web experiment deployment, real human data QC, final CogSci/EMNLP empirical results, and manuscript completion.

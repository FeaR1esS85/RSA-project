# RSA Project

**From Baseline Rational Speech Act (RSA) and Kao et al. (2014) Reproduction to Context-Aware RSA (CaRSA)**

A reproducible computational pragmatics & cognitive science research repository built step by step—starting from a differentiable PyTorch implementation of the Rational Speech Act (RSA) framework, verifying exact real-data replication of **Kao et al. (2014, *PNAS*)**, and progressively extending into **CaRSA** (*Context-Aware Rational Speech Act*) for socioeconomic hyperbole comprehension and Neuro-Symbolic LLM generalization.

---

## Project Evolution & Commit Log

This repository is updated stage by stage so every commit represents a self-contained, test-verified research milestone. See [`CHANGELOG.md`](CHANGELOG.md) for detailed scientific notes and verification logs per commit.

| Stage | Commit | Milestone | Key Verification / Deliverable | Status |
|---|---|---|---|---|
| **Stage 1** | `0d2cb56` | **Baseline RSA Engine & Audited Metrics** | Differentiable PyTorch $L_0 \to S_1 \to L_1$ engine (5 QUDs, round/sharp cost differential) + Steiger's $z$, JSD, BIC, and algebraic consistency checks | Done (`8/8` tests) |
| **Stage 2** | `e6c12b5` | **Kao et al. (2014, *PNAS*) Real-Data Reproduction** | Exact replication on original Stanford human datasets: WebPPL match **$r = 0.9999$**, Exp 1a Price **$r = 0.9639$**, Exp 1b Affect **$r = 0.9481$**; Weber-Fechner Beta-MLE fits Exp 3b at **$r = 0.988\text{–}0.998$** and improves Exp 1a/1b to **$r = 0.9648 / 0.9631$** | Done (`12/12` tests) |
| **Stage 3** | *upcoming* | **CaRSA De-Confounded Protocol & Stimuli** | Minimal-pair stimuli (6 everyday items × 3 socioeconomic tiers, zero luxury confounding), balanced Latin-square trial sets, and strict data contracts | In Progress |
| **Stage 4** | *upcoming* | **CaRSA 5-Model Ablations & Neuro-Symbolic Extension** | `Baseline` / `CaRSA-Affect` / `CaRSA-Price` / `CaRSA-Full` / `Empirical` LOIO-CV pipeline + LLM Zero-shot / RSA-CoT / Text-to-Prior benchmarks | Planned |
| **Stage 5** | *upcoming* | **Human Behavioral Data Collection & Final Analysis** | Web experiment deployment, QC cleaning, real-data evaluation, and CogSci / EMNLP manuscript artifacts | Planned |

---

## Current Milestone (Stage 2): Kao et al. (2014) *PNAS* Real-Data Replication

Running `scripts/00_reproduce_kao2014.py` against the original Stanford human behavioral datasets (archived in `polina-tsvilodub/number_interpretation`) reproduces all core findings of Kao, Wu, Bergen, & Goodman (2014) and empirically validates the 2-parameter **Weber-Fechner log-logistic** affective modulation curve before introducing socioeconomic context:

![Kao et al. (2014) Real-Data Reproduction](outputs/figures/kao2014_real_reproduction.png)

| Model Variant (Real Kao 2014 Stanford Data) | Exp 1a Price $r$ | Exp 1a RMSE | Exp 1a JSD | Exp 1b Affect $r$ | vs. Official WebPPL $r$ |
|---|---:|---:|---:|---:|---:|
| Kao RSA (Empirical Exp 3b Priors, fitted cost & $\lambda$) | `0.9639` | `0.0256` | `0.0079` | `0.9481` | `0.9999` |
| Kao RSA + **Weber-Fechner Beta-MLE** (2 params/item) | **`0.9648`** | **`0.0249`** | **`0.0071`** | **`0.9631`** | — |
| Kao RSA (Pure Bayesian, $\lambda = 1.0$) | `0.8691` | `0.0926` | `0.0554` | `0.9737` | — |

### Key Replication Takeaways
- **Exact Engine Equivalence**: Joint posterior predictions across all $n = 600$ `(object, utterance, state, affect)` cells match Stanford's official WebPPL reference (`best_model_preds_humanPriors.csv`) at **$r = 0.9999$**.
- **Hyperbole, Halo, and Literal Breakdown (Exp 1a)**: Literal $r = 0.942$, Pragmatic Halo $r = 0.962$, Hyperbole $r = 0.941$ (overall $r = 0.9639$, RMSE $= 0.0256$).
- **Conditional Affect Boost (Exp 2)**: Reproduces the positive hyperbole-over-literal affect shift for identical true prices $s$ (human `+0.0718`, model `+0.0304`).
- **Bridge to CaRSA**: Fitting our 2-parameter Weber-Fechner log-logistic curve via Beta-MLE to Kao's real Exp 3b affect ratings achieves $r = 0.9882$ (electric kettle, $\hat{\theta}=\$62.6$), $r = 0.9981$ (watch, $\hat{\theta}=\$155.1$), and $r = 0.9951$ (laptop, $\hat{\theta}=\$662.2$), and slightly outperforms the 10-point empirical lookup table when plugged into Exp 1.

---

## Current Repository Structure (`main`)

```text
RSA-project/
├── CHANGELOG.md                                 # Commit-by-commit research log
├── pyproject.toml                               # Package & pytest configuration
├── src/carsa/
│   ├── engine.py                                # Differentiable PyTorch L0 -> S1 -> L1 RSA engine
│   ├── affect.py                                # Weber-Fechner log-logistic curve + Beta-MLE + Bootstrap CI
│   └── metrics.py                               # Pearson r, Steiger's z, MSE/RMSE, JSD/KL, BIC, invariants
├── stimuli/
│   └── kao2014_benchmark.json                   # Canonical Kao (2014) item metadata
├── scripts/
│   ├── fetch_kao2014_data.sh                    # Fetches Kao (2014) Stanford human data into external/
│   └── 00_reproduce_kao2014.py                  # Full real-data Kao (2014) replication & 4-panel figure
├── tests/                                       # 12 automated mathematical & replication unit tests
└── outputs/
    ├── tables/kao2014_real_reproduction.json    # Audited real-data replication metrics
    └── figures/kao2014_real_reproduction.png    # 4-panel replication figure (plus .pdf)
```

---

## Quickstart

```bash
# 1. Fetch Kao et al. (2014) Stanford human datasets (saved to gitignored external/)
bash scripts/fetch_kao2014_data.sh

# 2. Run all mathematical & replication unit tests (12/12)
PYTHONPATH=src pytest -v

# 3. Reproduce Kao et al. (2014) PNAS on real human data
PYTHONPATH=src python3 scripts/00_reproduce_kao2014.py
```

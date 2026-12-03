#!/usr/bin/env python3
"""Milestone 1: Exact Real-Data Reproduction of Kao et al. (2014, PNAS).

Reproduces Kao, Wu, Bergen, & Goodman (2014) "Nonliteral understanding of number
words" (PNAS 111(33): 12002-12007) directly on the original Stanford human data:
  - Experiment 3a: Price priors P_S(s)          (experiment3a-normalized.csv)
  - Experiment 3b: Affect priors P_A(a=1 | s)   (experiment3b-raw.csv)
  - Experiment 1 : Listener L1(s | u) & L1(a|u) (experiment1-normalized.csv)
  - Experiment 2 : Conditional affect L1(a|s,u) (experiment2-raw.csv)
  - Official WebPPL reference check             (best_model_preds_humanPriors.csv)

Also tests our CaRSA Weber-Fechner Beta-MLE parameterization directly on Kao's
real Experiment 3b human affect data to validate the psychophysical bridge before
moving to socioeconomic context experiments.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_carsa")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr

from carsa.affect import fit_affect_beta_mle, weber_fechner_affect_np
from carsa.engine import CaRSAModel
from carsa.metrics import verify_metric_consistency

PRICES = [50, 51, 500, 501, 1000, 1001, 5000, 5001, 10000, 10001]
APPROX_BINS = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
IS_ROUND = [True, False] * 5
DOMAINS = ["electric kettle", "watch", "laptop"]
SHORT_NAMES = {"electric kettle": "kettle", "watch": "watch", "laptop": "laptop"}


def categorize_pair(u: int, s: int) -> str:
    """Categorize (utterance, interpreted_state) pair following Kao et al. (2014)."""
    u_bin = APPROX_BINS[PRICES.index(u)]
    s_bin = APPROX_BINS[PRICES.index(s)]
    if u == s:
        return "literal"
    if u_bin == s_bin:
        return "halo"
    if s < u:
        return "hyperbole"
    return "other"


def load_kao_real_data(data_dir: Path) -> dict:
    """Load and aggregate real Stanford human datasets from Kao et al. (2014)."""
    e3a = pd.read_csv(data_dir / "experiment3a-normalized.csv")
    e3b = pd.read_csv(data_dir / "experiment3b-raw.csv")
    e1 = pd.read_csv(data_dir / "experiment1-normalized.csv")
    e2 = pd.read_csv(data_dir / "experiment2-raw.csv")
    ref = pd.read_csv(data_dir / "best_model_preds_humanPriors.csv")

    e3b["state"] = e3b["stateRounded"] + (e3b["stateType"] == "sharp").astype(int)
    e2["domain"] = e2["domain"].str.strip()
    e2["u_state"] = e2["utteranceRounded"] + (e2["utteranceType"] == "sharp").astype(int)
    e2["s_state"] = e2["stateRounded"] + (e2["stateType"] == "sharp").astype(int)

    priors_emp = {}
    priors_wf = {}
    wf_fits = {}
    human_exp1_p = {}
    human_exp1_p_ci = {}
    human_exp1_a = {}
    human_exp2_cond_a = {}

    rng = np.random.default_rng(42)

    for dom in DOMAINS:
        # Exp 3a: Price Prior P_S(s)
        ps_s = e3a[e3a["domain"] == dom].groupby("state")["stateProb"].mean()
        p_s = np.array([float(ps_s.loc[p]) for p in PRICES], dtype=float)
        p_s = p_s / p_s.sum()

        # Exp 3b: Empirical Affect Prior P_A(a=1 | s) & Weber-Fechner Beta-MLE
        sub3b = e3b[e3b["domain"] == dom]
        pa_s = sub3b.groupby("state")["affectProb"].mean()
        p_a_emp = np.array([float(pa_s.loc[p]) for p in PRICES], dtype=float)

        fit = fit_affect_beta_mle(sub3b["state"].to_numpy(), sub3b["affectProb"].to_numpy())
        p_a_wf = weber_fechner_affect_np(PRICES, fit.theta, fit.beta)
        r_wf = float(pearsonr(p_a_emp, p_a_wf)[0])
        rmse_wf = float(np.sqrt(np.mean((p_a_emp - p_a_wf) ** 2)))

        priors_emp[dom] = (p_s, p_a_emp)
        priors_wf[dom] = (p_s, p_a_wf)
        wf_fits[dom] = {
            "theta": round(fit.theta, 2),
            "beta": round(fit.beta, 4),
            "phi": round(fit.phi, 3),
            "log_likelihood": round(fit.log_likelihood, 2),
            "r_vs_empirical_means": round(r_wf, 4),
            "rmse_vs_empirical_means": round(rmse_wf, 4),
        }

        # Exp 1: Human price & affect posteriors (+ Bootstrap 95% CIs)
        sub1 = e1[e1["domain"] == dom]
        hp_mat = np.zeros((len(PRICES), len(PRICES)), dtype=float)
        hp_lo = np.zeros_like(hp_mat)
        hp_hi = np.zeros_like(hp_mat)
        ha_vec = np.zeros(len(PRICES), dtype=float)

        for u_idx, u in enumerate(PRICES):
            u_sub = sub1[sub1["utterance"] == u]
            piv = u_sub.pivot(index="workerID", columns="state", values="stateProb")[PRICES].to_numpy()
            mean_p = piv.mean(axis=0)
            mean_p = mean_p / mean_p.sum()
            b_idx = rng.integers(0, len(piv), size=(400, len(piv)))
            b_means = piv[b_idx].mean(axis=1)
            hp_mat[u_idx] = mean_p
            hp_lo[u_idx] = np.percentile(b_means, 2.5, axis=0)
            hp_hi[u_idx] = np.percentile(b_means, 97.5, axis=0)
            ha_vec[u_idx] = float(u_sub.groupby("workerID")["affectProb"].first().mean())

        human_exp1_p[dom] = hp_mat
        human_exp1_p_ci[dom] = (hp_lo, hp_hi)
        human_exp1_a[dom] = ha_vec

        # Exp 2: Conditional affect P(a=1 | s, u)
        sub2 = e2[e2["domain"] == dom].groupby(["u_state", "s_state"])["affectProb"].mean()
        human_exp2_cond_a[dom] = {
            (int(u_s), int(s_s)): float(v) for (u_s, s_s), v in sub2.items()
        }

    return {
        "e3b": e3b,
        "ref": ref,
        "priors_emp": priors_emp,
        "priors_wf": priors_wf,
        "wf_fits": wf_fits,
        "human_exp1_p": human_exp1_p,
        "human_exp1_p_ci": human_exp1_p_ci,
        "human_exp1_a": human_exp1_a,
        "human_exp2_cond_a": human_exp2_cond_a,
    }


def fit_cost_and_lambda(priors: dict, human_exp1_p: dict) -> tuple[float, float]:
    """Grid-search (cost_sharp, listener_lambda) minimizing Exp 1 price MSE (Kao 2014 method)."""
    best = (1e9, 0.2, 0.45)
    for c in np.linspace(0.0, 2.0, 41):
        rsa = CaRSAModel(PRICES, APPROX_BINS, IS_ROUND, alpha=1.0, cost_round=0.0, cost_sharp=float(c))
        raw = {dom: rsa.infer_l1_numpy(*priors[dom])["joint"] for dom in DOMAINS}
        for lam in np.linspace(0.15, 1.0, 35):
            sq_err = 0.0
            n_tot = 0
            for dom in DOMAINS:
                j = raw[dom] ** lam
                j = j / j.sum(axis=(1, 2), keepdims=True)
                mp = j.sum(axis=-1)
                sq_err += float(np.sum((human_exp1_p[dom] - mp) ** 2))
                n_tot += mp.size
            mse = sq_err / n_tot
            if mse < best[0]:
                best = (mse, float(c), float(lam))
    return best[1], best[2]


def evaluate_kao_model(
    priors: dict,
    data: dict,
    cost_sharp: float,
    listener_lambda: float,
) -> tuple[dict, dict]:
    """Evaluate a (cost_sharp, listener_lambda) model across Exp 1a, Exp 1b, Exp 2, & WebPPL ref."""
    rsa = CaRSAModel(
        PRICES,
        APPROX_BINS,
        IS_ROUND,
        alpha=1.0,
        cost_round=0.0,
        cost_sharp=cost_sharp,
        listener_lambda=listener_lambda,
    )

    hp_all, mp_all, cats_all = [], [], []
    ha_all, ma_all = [], []
    h2_all, m2_all = [], []
    h2_lit, h2_hyp, m2_lit, m2_hyp = [], [], [], []
    ref_vals, my_vals = [], []
    per_dom_outs = {}

    ref = data["ref"]
    for dom in DOMAINS:
        out = rsa.infer_l1_numpy(*priors[dom])
        per_dom_outs[dom] = out

        hp = data["human_exp1_p"][dom]
        mp = out["price_posterior"]
        ha = data["human_exp1_a"][dom]
        ma = out["affect_posterior"]

        for u_i, u in enumerate(PRICES):
            for s_i, s in enumerate(PRICES):
                hp_all.append(hp[u_i, s_i])
                mp_all.append(mp[u_i, s_i])
                cats_all.append(categorize_pair(u, s))
        ha_all.extend(ha.tolist())
        ma_all.extend(ma.tolist())

        # Exp 2 conditional affect P(a=1 | s, u)
        cond_a = out["cond_affect_posterior"]
        for (u_s, s_s), h_val in data["human_exp2_cond_a"][dom].items():
            m_val = float(cond_a[PRICES.index(u_s), PRICES.index(s_s)])
            h2_all.append(h_val)
            m2_all.append(m_val)
            if u_s == s_s:
                h2_lit.append(h_val)
                m2_lit.append(m_val)
            elif u_s > s_s:
                h2_hyp.append(h_val)
                m2_hyp.append(m_val)

        # Reference WebPPL joint comparison
        rsub = ref[ref["object"] == SHORT_NAMES[dom]]
        for _, row in rsub.iterrows():
            ref_vals.append(float(row["probability"]))
            my_vals.append(
                float(out["joint"][PRICES.index(int(row["utterance"])), PRICES.index(int(row["state"])), int(row["affect"])])
            )

    hp_arr, mp_arr = np.asarray(hp_all), np.asarray(mp_all)
    ha_arr, ma_arr = np.asarray(ha_all), np.asarray(ma_all)
    cats_arr = np.asarray(cats_all)

    price_r, price_p = pearsonr(hp_arr, mp_arr)
    price_mse = float(np.mean((hp_arr - mp_arr) ** 2))
    verify_metric_consistency(hp_arr, mp_arr, float(price_r), price_mse)

    # Row-wise JSD across all 30 (domain, utterance) distributions
    hp_rows = np.concatenate([data["human_exp1_p"][d] for d in DOMAINS], axis=0)
    mp_rows = np.concatenate([per_dom_outs[d]["price_posterior"] for d in DOMAINS], axis=0)
    price_jsd = float(np.mean([jensenshannon(hp_rows[i], mp_rows[i]) ** 2 for i in range(len(hp_rows))]))

    affect_r, affect_p = pearsonr(ha_arr, ma_arr)
    affect_mse = float(np.mean((ha_arr - ma_arr) ** 2))
    verify_metric_consistency(ha_arr, ma_arr, float(affect_r), affect_mse)

    by_cat = {}
    for cat in ("literal", "halo", "hyperbole"):
        mask = cats_arr == cat
        r_c = float(pearsonr(hp_arr[mask], mp_arr[mask])[0])
        rmse_c = float(np.sqrt(np.mean((hp_arr[mask] - mp_arr[mask]) ** 2)))
        by_cat[cat] = {"n": int(mask.sum()), "r": round(r_c, 4), "rmse": round(rmse_c, 4)}

    metrics = {
        "cost_sharp": round(cost_sharp, 4),
        "listener_lambda": round(listener_lambda, 4),
        "exp1_price_r": round(float(price_r), 4),
        "exp1_price_p": float(price_p),
        "exp1_price_mse": round(price_mse, 6),
        "exp1_price_rmse": round(float(np.sqrt(price_mse)), 4),
        "exp1_price_jsd": round(price_jsd, 5),
        "exp1_price_by_category": by_cat,
        "exp1_affect_r": round(float(affect_r), 4),
        "exp1_affect_p": float(affect_p),
        "exp1_affect_rmse": round(float(np.sqrt(affect_mse)), 4),
        "exp2_cond_affect_r": round(float(pearsonr(h2_all, m2_all)[0]), 4),
        "exp2_human_hyperbole_boost": round(float(np.mean(h2_hyp) - np.mean(h2_lit)), 4),
        "exp2_model_hyperbole_boost": round(float(np.mean(m2_hyp) - np.mean(m2_lit)), 4),
        "vs_official_webppl_r": round(float(pearsonr(ref_vals, my_vals)[0]), 6),
        "vs_official_webppl_max_abs_diff": round(float(np.max(np.abs(np.asarray(ref_vals) - np.asarray(my_vals)))), 6),
    }
    return metrics, per_dom_outs


def plot_kao2014_reproduction(
    data: dict,
    outs_emp: dict,
    metrics_emp: dict,
    out_dir: Path,
) -> None:
    """Create 4-panel publication-grade Kao et al. (2014) replication figure."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "figure.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))

    # Panel A: Real Kao Exp 3b Affect Priors + Weber-Fechner Beta-MLE Fits
    ax = axes[0, 0]
    dom_colors = {"electric kettle": "#D64045", "watch": "#467599", "laptop": "#1D3354"}
    s_grid = np.geomspace(40, 12000, 200)
    e3b = data["e3b"]
    rng = np.random.default_rng(42)
    round_prices = [50, 500, 1000, 5000, 10000]
    for dom in DOMAINS:
        fit = data["wf_fits"][dom]
        y_wf = weber_fechner_affect_np(s_grid, fit["theta"], fit["beta"])
        ax.plot(
            s_grid,
            y_wf,
            color=dom_colors[dom],
            lw=2.0,
            label=f"{dom.title()} ($\\hat{{\\theta}}$=\\${fit['theta']:.0f}, $r$={fit['r_vs_empirical_means']:.3f})",
        )
        sub = e3b[e3b["domain"] == dom]
        means, lo_e, hi_e = [], [], []
        for p in round_prices:
            vals = sub[sub["state"] == p]["affectProb"].to_numpy()
            m = float(vals.mean())
            b = vals[rng.integers(0, len(vals), size=(300, len(vals)))].mean(axis=1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            means.append(m)
            lo_e.append(max(m - lo, 0.0))
            hi_e.append(max(hi - m, 0.0))
        ax.errorbar(round_prices, means, yerr=[lo_e, hi_e], fmt="o", ms=5, capsize=2.5, color=dom_colors[dom])
    ax.axhline(0.5, color="#999999", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("Actual Price $s$ (USD, log scale)")
    ax.set_ylabel(r"Affect Prior $P_A(a=\mathrm{expensive} \mid s)$")
    ax.set_title("A. Real Kao (2014) Exp 3b vs. Weber-Fechner Beta-MLE")
    ax.legend(frameon=False, loc="lower right")

    # Panel B: Exp 1a Price Posteriors (Model vs Real Human, colored by Literal/Halo/Hyperbole)
    ax = axes[0, 1]
    cat_styles = {
        "literal": ("#1D3557", "o", "Literal ($s=u$)"),
        "halo": ("#E07A5F", "s", "Halo ($s \\approx u$)"),
        "hyperbole": ("#2A9D8F", "^", "Hyperbole ($s < u$)"),
        "other": ("#BDBDBD", "x", "Other ($s > u$)"),
    }
    for cat, (col, mk, lbl) in cat_styles.items():
        xs, ys = [], []
        for dom in DOMAINS:
            hp = data["human_exp1_p"][dom]
            mp = outs_emp[dom]["price_posterior"]
            for u_i, u in enumerate(PRICES):
                for s_i, s in enumerate(PRICES):
                    if categorize_pair(u, s) == cat:
                        xs.append(mp[u_i, s_i])
                        ys.append(hp[u_i, s_i])
        ax.scatter(xs, ys, c=col, marker=mk, s=22, alpha=0.72, label=lbl)
    ax.plot([0, 0.72], [0, 0.72], "--", color="#333333", lw=1.0)
    ax.set_xlabel("RSA Model Price Posterior $L_1(s \\mid u)$")
    ax.set_ylabel("Kao (2014) Real Human Posterior")
    ax.set_title(
        f"B. Exp 1a Price Posterior ($n=300$, $r={metrics_emp['exp1_price_r']:.3f}$, RMSE={metrics_emp['exp1_price_rmse']:.3f})"
    )
    ax.legend(frameon=False, loc="lower right")

    # Panel C: Exp 1b Affect Posteriors (Model vs Real Human)
    ax = axes[1, 0]
    for dom in DOMAINS:
        ha = data["human_exp1_a"][dom]
        ma = outs_emp[dom]["affect_posterior"]
        ax.scatter(ma, ha, c=dom_colors[dom], s=42, alpha=0.85, label=dom.title())
    ax.plot([0.1, 1.0], [0.1, 1.0], "--", color="#333333", lw=1.0)
    ax.set_xlabel("RSA Model Affect Posterior $L_1(a=1 \\mid u)$")
    ax.set_ylabel("Kao (2014) Real Human Affect Judgment")
    ax.set_title(
        f"C. Exp 1b Affect Posterior ($n=30$, $r={metrics_emp['exp1_affect_r']:.3f}$, RMSE={metrics_emp['exp1_affect_rmse']:.3f})"
    )
    ax.legend(frameon=False, loc="lower right")

    # Panel D: Iconic Kao (2014) Hyperbole Pull-Back — u = $10,000 for Electric Kettle vs Watch vs Laptop
    ax = axes[1, 1]
    u_idx = PRICES.index(10000)
    tier_labels = ["$50", "$500", "$1k", "$5k", "$10k"]
    x = np.arange(5)
    bins_arr = np.asarray(APPROX_BINS)
    for dom in ("electric kettle", "laptop"):
        hp = data["human_exp1_p"][dom][u_idx]
        mp = outs_emp[dom]["price_posterior"][u_idx]
        h_bin = [hp[bins_arr == b].sum() for b in range(5)]
        m_bin = [mp[bins_arr == b].sum() for b in range(5)]
        col = dom_colors[dom]
        ax.plot(x, h_bin, "o-", color=col, lw=2.0, ms=5.5, label=f"{dom.title()} (Human)")
        ax.plot(x, m_bin, "s--", color=col, lw=1.6, ms=4.5, alpha=0.8, label=f"{dom.title()} (RSA)")
    ax.set_xticks(x)
    ax.set_xticklabels(tier_labels)
    ax.set_xlabel("Interpreted Price Tier $s$ (USD)")
    ax.set_ylabel(r"Binned Posterior $L_1(s \mid u=\$10,000)$")
    ax.set_title(r"D. Hyperbole Decoding for $u = \$10,000$: Kettle vs. Laptop")
    ax.legend(frameon=False, loc="upper center", ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "kao2014_real_reproduction.png", bbox_inches="tight")
    fig.savefig(out_dir / "kao2014_real_reproduction.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "external" / "number_interpretation" / "human_data"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Kao (2014) human data directory not found at {data_dir}. "
            "Clone polina-tsvilodub/number_interpretation into external/number_interpretation."
        )

    data = load_kao_real_data(data_dir)

    print("=" * 82)
    print("Kao et al. (2014, PNAS) REAL HUMAN DATA REPRODUCTION REPORT")
    print("=" * 82)

    print("\n1. Weber-Fechner Beta-MLE Fit to Real Kao (2014) Exp 3b Affect Priors:")
    for dom, f in data["wf_fits"].items():
        print(
            f"   {dom:16s} | theta=${f['theta']:6.1f} | beta={f['beta']:.3f} | "
            f"vs empirical means: r={f['r_vs_empirical_means']:.4f}, RMSE={f['rmse_vs_empirical_means']:.4f}"
        )

    # Fit exact Kao (2014) parameters (cost_sharp, listener_lambda) on empirical priors
    c_emp, lam_emp = fit_cost_and_lambda(data["priors_emp"], data["human_exp1_p"])
    metrics_emp, outs_emp = evaluate_kao_model(data["priors_emp"], data, c_emp, lam_emp)

    # Also evaluate pure Bayesian (lambda=1.0) and Weber-Fechner parametric affect prior!
    metrics_pure, _ = evaluate_kao_model(data["priors_emp"], data, c_emp, 1.0)
    c_wf, lam_wf = fit_cost_and_lambda(data["priors_wf"], data["human_exp1_p"])
    metrics_wf, _ = evaluate_kao_model(data["priors_wf"], data, c_wf, lam_wf)

    print("\n2. Model Performance Against Real Kao (2014) Human Data (Exp 1a, 1b, 2):")
    for label, m in [
        ("Kao RSA (Empirical Priors, fitted cost & lambda)", metrics_emp),
        ("Kao RSA (Weber-Fechner Affect Priors, CaRSA-style)", metrics_wf),
        ("Kao RSA (Pure Bayesian, lambda=1.0)", metrics_pure),
    ]:
        print(
            f"   {label:52s} | Price r={m['exp1_price_r']:.4f} (RMSE={m['exp1_price_rmse']:.4f}, JSD={m['exp1_price_jsd']:.4f}) | "
            f"Affect r={m['exp1_affect_r']:.4f}"
        )

    print("\n3. Exp 1a Price Posterior Breakdown (Kao RSA, Empirical Priors):")
    for cat, stats in metrics_emp["exp1_price_by_category"].items():
        print(f"   {cat:12s} (n={stats['n']:3d}) | r={stats['r']:.4f} | RMSE={stats['rmse']:.4f}")

    print("\n4. Official Stanford WebPPL Cross-Check (best_model_preds_humanPriors.csv):")
    print(
        f"   Joint posterior match (n=600): r={metrics_emp['vs_official_webppl_r']:.6f}, "
        f"max_abs_diff={metrics_emp['vs_official_webppl_max_abs_diff']:.6f}"
    )

    print("\n5. Exp 2 Conditional Affect P(a=1 | s, u) Hyperbole Boost Check:")
    print(
        f"   Overall r={metrics_emp['exp2_cond_affect_r']:.4f} | "
        f"Human boost (u>s vs u=s): {metrics_emp['exp2_human_hyperbole_boost']:+.4f} | "
        f"Model boost: {metrics_emp['exp2_model_hyperbole_boost']:+.4f}"
    )

    # Strict reproduction assertions
    checks = {
        "matches_official_webppl_r_gt_0.9998": metrics_emp["vs_official_webppl_r"] > 0.9998,
        "reproduces_pnas_exp1_price_r_gt_0.96": metrics_emp["exp1_price_r"] > 0.96,
        "reproduces_pnas_exp1_affect_r_gt_0.94": metrics_emp["exp1_affect_r"] > 0.94,
        "weber_fechner_matches_real_exp3b_r_gt_0.98": all(
            f["r_vs_empirical_means"] > 0.98 for f in data["wf_fits"].values()
        ),
        "weber_fechner_matches_or_beats_empirical_on_exp1": (
            metrics_wf["exp1_price_r"] >= metrics_emp["exp1_price_r"] - 0.005
            and metrics_wf["exp1_affect_r"] >= metrics_emp["exp1_affect_r"]
        ),
        "exp2_positive_hyperbole_affect_boost": (
            metrics_emp["exp2_human_hyperbole_boost"] > 0.0
            and metrics_emp["exp2_model_hyperbole_boost"] > 0.0
        ),
    }

    print("\n--- Formal Reproduction Verification ---")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        assert ok, f"Kao (2014) real-data reproduction check failed: {name}"

    tables_dir = root / "outputs" / "tables"
    figs_dir = root / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    plot_kao2014_reproduction(data, outs_emp, metrics_emp, figs_dir)

    report = {
        "source_data": str(data_dir),
        "weber_fechner_exp3b_fits": data["wf_fits"],
        "kao_rsa_empirical_priors": metrics_emp,
        "kao_rsa_weber_fechner_priors": metrics_wf,
        "kao_rsa_pure_bayesian_lambda1": metrics_pure,
        "checks": checks,
    }
    out_json = tables_dir / "kao2014_real_reproduction.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved reproduction report -> {out_json}")
    print(f"Saved reproduction figure -> {figs_dir / 'kao2014_real_reproduction.png'}")


if __name__ == "__main__":
    main()

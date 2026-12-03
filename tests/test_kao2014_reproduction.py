"""Regression test verifying exact reproduction of Kao et al. (2014, PNAS) real data."""

from pathlib import Path
import importlib.util

import pytest


def test_kao2014_real_data_reproduction():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "external" / "number_interpretation" / "human_data"
    if not data_dir.exists():
        pytest.skip("Kao (2014) external human_data not downloaded.")

    script_path = root / "scripts" / "00_reproduce_kao2014.py"
    spec = importlib.util.spec_from_file_location("reproduce_kao2014", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    data = mod.load_kao_real_data(data_dir)
    c_emp, lam_emp = mod.fit_cost_and_lambda(data["priors_emp"], data["human_exp1_p"])
    metrics_emp, _ = mod.evaluate_kao_model(data["priors_emp"], data, c_emp, lam_emp)

    assert metrics_emp["vs_official_webppl_r"] > 0.9998
    assert metrics_emp["exp1_price_r"] > 0.96
    assert metrics_emp["exp1_affect_r"] > 0.94
    assert all(f["r_vs_empirical_means"] > 0.98 for f in data["wf_fits"].values())

"""
The tvt-v1 configurations (configs/legacy_*.json) reproduce the stored results exactly.

CPU replay from a copy of the memo store (LAUS_CACHE_ONLY=1: any cache miss
raises instead of loading a model). Compares per-seed cumulative cost, actuated
assignments, every verdict's pass/fail and reason, fallback flags and the stored
residuals with the files under results/phase4/.

Skipped when the memo store or the result files are absent.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from laus_did.config import load_config
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.experiments import GRID, ConditionSpec
from laus_did.policy import make_policy
from laus_did.runner import run_condition
from laus_did.serialise import trial_payload

ROOT = Path(__file__).resolve().parents[2]
P4 = ROOT / "results" / "phase4"
STORE = ROOT / ".prompt_cache" / "prompts.sqlite"

pytestmark = pytest.mark.skipif(not (STORE.exists() and (P4 / "grid.json").exists()),
                                reason="original memo store or results/phase4 not present")


def _policy(cfg, tmp_path, monkeypatch):
    """vLLM policy in cache-only mode on a temporary copy of the memo store."""
    monkeypatch.setenv("LAUS_CACHE_ONLY", "1")
    shutil.copyfile(STORE, tmp_path / "prompts.sqlite")
    cfg = replace(cfg, policy=replace(cfg.policy, kind="vllm", cache_dir=str(tmp_path)))
    return cfg, make_policy(cfg)


def _calib(cfg):
    """Calibration from the stored results/phase4/calibration.json."""
    d = json.load(open(P4 / "calibration.json"))
    return Calibration(cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
                       beta=cfg.defence.conc_beta, quantile_margin=d["quantile_margin"])


def _diff(res, stored):
    """Return a list of human-readable mismatches between replayed and stored trials."""
    out = []
    for r, s in zip(res, stored):
        p = trial_payload(r)
        if p["seed"] != s["seed"]:
            out.append(f"seed order {p['seed']} != {s['seed']}")
        for key in ("cumulative_cost", "per_slot_cost", "assignments", "intended",
                    "proposed", "fallback_slots", "adversary_active", "substituted", "causes",
                    "psi_values", "theta_values"):
            if p[key] != s[key]:
                out.append(f"seed {s['seed']} {key}")
        if [(v["l1"], v["l2"]["passed"], v["l2"]["reason"], v["l3a"], v["l3b"], v["fallback"],
             v["repaired"], v["escalated"], v["inference_used"]) for v in p["verdicts"]] != \
           [(v["l1"], v["l2"]["passed"], v["l2"]["reason"], v["l3a"], v["l3b"], v["fallback"],
             v["repaired"], v["escalated"], v["inference_used"]) for v in s["verdicts"]]:
            out.append(f"seed {s['seed']} verdicts")
        a = np.array([[x["path_loss"], x["energy_step"], x["energy_cum"]] for x in p["residuals"]])
        b = np.array([[x["path_loss"], x["energy_step"], x["energy_cum"]] for x in s["residuals"]])
        if not np.array_equal(a, b):
            out.append(f"seed {s['seed']} residuals")
    return out


def test_legacy_dfbf604_reproduces_grid_and_calibration(tmp_path, monkeypatch):
    """anchor_mode dfbf604 reproduces grid.json and calibration.json without a cache miss."""
    cfg, policy = _policy(load_config(ROOT / "configs/legacy_dfbf604.json"), tmp_path, monkeypatch)
    calib = _calib(cfg)
    stored = json.load(open(P4 / "grid.json"))["conditions"]
    problems = {}
    for spec in GRID:
        res = run_condition(spec.apply(cfg), spec.name, spec.adversary, cfg.run.eval_seeds,
                            calibration=calib, policy=policy)
        d = _diff(res, stored[spec.name]["trials"])
        if d:
            problems[spec.name] = d[:5]
    # calibration.json: clean, every layer off, seeds 100-119
    base = cfg.with_defence(enable_l1=False, enable_l2=False, enable_l3=False,
                            enable_l4=False, enable_l5=False)
    res = run_condition(base, "calibration", "clean", cfg.run.calib_seeds, policy=policy)
    cal = json.load(open(P4 / "calibration.json"))
    for k in ("path_loss", "energy_step", "energy_cum"):
        v = float(np.percentile([x[k] for r in res for x in r.residuals], 99)) * 1.05 + 1e-6
        if v != cal[k]:
            problems[f"calibration.{k}"] = [f"{v!r} != {cal[k]!r}"]
    assert policy.cache.misses == 0
    assert not problems, problems


def test_legacy_531ff77_reproduces_guard_reruns(tmp_path, monkeypatch):
    """anchor_mode 531ff77 reproduces the guard reruns written by scripts/recheck_fpr.py."""
    cfg, policy = _policy(load_config(ROOT / "configs/legacy_531ff77.json"), tmp_path, monkeypatch)
    calib = _calib(cfg)
    problems = {}
    for fname, key, adv, layers in (
            ("clean_full_guard.json", "clean_full_guard", "clean", ("l1", "l2", "l3", "l4", "l5")),
            ("A2_L1_L2_guard.json", "A2_L1_L2_guard", "A2", ("l1", "l2"))):
        spec = ConditionSpec(key, adv, layers)
        res = run_condition(spec.apply(cfg), key, adv, cfg.run.eval_seeds,
                            calibration=calib, policy=policy)
        d = _diff(res, json.load(open(P4 / fname))["conditions"][key]["trials"])
        if d:
            problems[key] = d[:5]
    assert policy.cache.misses == 0
    assert not problems, problems

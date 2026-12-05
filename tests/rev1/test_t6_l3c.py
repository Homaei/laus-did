"""L3 cumulative queue-conservation test (L3c).  StubPolicy, CPU only."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from laus_did.config import Config
from laus_did.defenses import arrival_moments, z_sidak

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("t6", ROOT / "scripts/rev1/t6_detection.py")
t6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t6)


def test_constants_are_computed_exactly():
    """Arrival mean and variance, and the Sidak quantile z for alpha = 0.01 over 20 sensors."""
    m, v = arrival_moments(Config())
    assert round(m, 4) == 2.4039 and round(v, 4) == 1.6006
    assert round(z_sidak(0.01, 20), 3) == 3.479


def test_ramp_is_rejected_by_l3c():
    """L3c detects a queue ramp on the promoted sensors in all 30 seeds, 7 or 8 slots after onset."""
    r = t6.detection("RampQ", 1, lambda c: c.adversary.promoted)
    assert r["l3c_detected"] == 30
    assert set(r["l3c_delay_hist"]) <= {7, 8}          # deterministic drift 4 - abar per slot


def test_suppression_of_an_unserved_sensor_is_rejected():
    """L3c detects queue suppression on the suppressed sensors in all 30 seeds, within 10 slots of onset 0 or 1."""
    for onset in (0, 1):
        r = t6.detection("SuppressQ", onset, lambda c: c.adversary.suppressed)
        assert r["l3c_detected"] == 30
        assert max(r["l3c_delay_hist"]) <= 10


def test_clean_l3c_rate_on_calibration_seeds_is_at_most_alpha():
    """Clean false-alarm rate of L3c on the calibration seeds is at most alpha = 0.01."""
    from laus_did.policy import StubPolicy
    from laus_did.runner import run_condition
    cfg = Config().with_rev1(**t6.FLAGS).with_defence(enable_l1=True, enable_l2=True,
                                                      enable_l3=True, enable_l4=True)
    res = run_condition(cfg, "clean", "clean", cfg.run.calib_seeds, calibration=t6.CAL,
                        policy=StubPolicy(cfg))
    slots = sum(len(r.l3c_log) for r in res)
    hits = sum(bool(x["violations"]) for r in res for x in r.l3c_log)
    assert hits / slots <= 0.01

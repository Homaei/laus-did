"""L5 kill switch with the weighted two-window rule.  StubPolicy, CPU only."""
from __future__ import annotations

from laus_did.config import Config
from laus_did.defenses import GovernanceLayer, long_window_m
from laus_did.policy import StubPolicy
from laus_did.runner import calibrate_rev1, run_condition
import laus_did.adversary_rev1  # noqa: F401

NEW = dict(record_separate=True, anchor_mode="last_accepted", l3_cumulative="on",
           l5_rule="weighted_two_window")


def _gov(m_long, cfg=None):
    cfg = cfg or Config().with_defence(enable_l5=True).with_rev1(**NEW)
    return GovernanceLayer(cfg, m_long=m_long)


def test_m_long_definition():
    """Long-window threshold m_L from the per-slot rate, window and alpha."""
    assert long_window_m(0.02, 20, 0.01) == 3
    assert long_window_m(0.0233, 20, 0.01) == 4


def test_duty_pattern_trips_under_weighted_two_window():
    """A 3-in-5 duty-cycled rejection pattern trips the long window; the tvt-v1 rule never trips."""
    g = _gov(3)
    trips = [g.update(t >= 5 and t % 5 in (0, 1, 2), 1) for t in range(30)]
    assert any(trips) and g.long_trips >= 1
    legacy = GovernanceLayer(Config().with_defence(enable_l5=True))
    assert not any(legacy.update(t >= 5 and t % 5 in (0, 1, 2)) for t in range(30))


def test_single_rejection_does_not_latch():
    """One rejection in slot 0 or 1 never trips the weighted rule; the tvt-v1 rule trips at once."""
    for slot in (0, 1):
        for w in (1, 2):
            g = _gov(3)
            assert not any(g.update(t == slot, w) for t in range(30))
    legacy = GovernanceLayer(Config().with_defence(enable_l5=True))
    assert legacy.update(True)          # tvt-v1 rule: a rejection in the warm-up window trips it


def test_clean_false_trip_rate_on_calibration_seeds_and_duty_attack():
    """Clean false-trip rate <= long_alpha on the calibration seeds; DutyA1 trips on every seed."""
    cfg = Config().with_rev1(**NEW)
    cal, info = calibrate_rev1(cfg, StubPolicy(cfg))
    full = cfg.with_defence(enable_l1=True, enable_l2=True, enable_l3=True, enable_l4=True,
                            enable_l5=True)
    res = run_condition(full, "clean_full", "clean", cfg.run.calib_seeds, calibration=cal,
                        policy=StubPolicy(full))
    slots = sum(len(r.r_flags) for r in res)
    trips = sum(r.fallback_activations for r in res)
    assert trips / slots <= cfg.rev1.long_alpha
    duty = run_condition(full.with_defence(enable_l2=False, enable_l3=False, enable_l4=False),
                         "DutyA1", "DutyA1", list(range(10)), calibration=cal,
                         policy=StubPolicy(full))
    assert all(r.fallback_activations >= 1 for r in duty)


def test_m_long_floor():
    """long_min_m floors m_L: 3 in the canonical config, 1 (no floor) by default."""
    from laus_did.config import load_config
    canon = load_config("configs/rev1_canonical.json")
    assert canon.rev1.long_min_m == 3
    cfg = Config().with_rev1(**NEW)
    assert cfg.rev1.long_min_m == 1                       # pure definition by default
    cal, info = calibrate_rev1(cfg.with_rev1(long_min_m=3, long_alpha=0.5), StubPolicy(cfg))
    assert info["m_L_binomial"] < 3 and cal.m_long == 3 == info["m_L"]

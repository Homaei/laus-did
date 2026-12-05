"""Authenticated navigation channel for the geometry used by L2.  StubPolicy, CPU only."""
from __future__ import annotations

import hashlib
import hmac

import numpy as np
import pytest

from laus_did.adversary import Adversary, AdversaryResult
from laus_did.config import Config, load_config
from laus_did.defenses import CrossModalCheck, CrossModalThresholds
from laus_did.navigation import DefenseBlind, NavFix, nav_canonical
from laus_did.observation import AgenticMemory, Observation
from laus_did.policy import StubPolicy
from laus_did.runner import Trial, run_condition

CANON = load_config("configs/rev1_canonical.json")
NAV_ONLY = Config().with_rev1(position_source="nav_channel", nav_keys_hex=CANON.rev1.nav_keys_hex)
TH = CrossModalThresholds(1.8767, 0.2517, 0.2714)
FULL = dict(enable_l1=True, enable_l2=True, enable_l3=True, enable_l4=True, enable_l5=True)


class GeoSpoof(Adversary):
    """Controls M3: rewrites both geometry fields of the Observation and re-signs."""
    name = "GeoSpoof"

    def act(self, signed, signer, memory):
        o = signed.obs.copy()
        o.uav_xy = o.uav_xy + 30.0
        o.sensor_xy = o.sensor_xy[::-1].copy()
        return AdversaryResult(signer.sign(o), None, False)


def _lockstep(cfg, adversary, seeds=(0, 1, 2), hook=None):
    """Run trials slot by slot; hook(fixes, slot) may tamper with the nav fixes."""
    from laus_did.defenses import Calibration
    calib = Calibration(cross_modal=TH, beta=cfg.defence.conc_beta)
    trials = [Trial(cfg, s, "t1", adversary(cfg), calib) for s in seeds]
    for tr in trials:
        tr.nav_tamper = hook
    pol = StubPolicy(cfg)
    for _ in range(cfg.mission.horizon):
        for tr in trials:
            p = tr.prepare()
            tr.finish(None if p is None else pol.decide_batch([p], [tr._pending["obs"]])[0])
    return [tr.result for tr in trials]


def _pl(results):
    return [[x["path_loss"] for x in r.residuals] for r in results]


def test_unit_residuals_ignore_observation_geometry():
    """With geometry supplied, L2 residuals do not read the Observation's geometry fields."""
    cfg = NAV_ONLY
    rng = np.random.default_rng(1)
    uav = rng.uniform(0, 100, (3, 2))
    sxy = rng.uniform(0, 100, (20, 2))
    obs = Observation(slot=0, queue=np.ones(20), energy=np.full(20, 50.0),
                      path_loss=np.full(20, 75.0), sensor_xy=sxy, uav_xy=uav)
    l2 = CrossModalCheck(cfg, TH)
    mem = AgenticMemory(5, 20)
    r0 = l2.residuals(obs, mem, (uav, sxy))
    obs.uav_xy = uav + 50.0
    obs.sensor_xy = sxy * 0.0
    assert l2.residuals(obs, mem, (uav, sxy)) == r0
    obs.uav_xy, obs.sensor_xy = DefenseBlind("uav_xy"), DefenseBlind("sensor_xy")
    assert l2.residuals(obs, mem, (uav, sxy)) == r0


def test_defense_blind_raises_on_read():
    """DefenseBlind raises on array conversion and indexing, so a read by a defence fails loudly."""
    with pytest.raises(AssertionError):
        np.asarray(DefenseBlind("uav_xy"))
    with pytest.raises(AssertionError):
        DefenseBlind("uav_xy")[0]


def test_spoofed_observation_geometry_leaves_l2_unchanged_in_nav_mode():
    """Spoofed geometry does not change L2 residuals with position_source="nav_channel"."""
    cfg = NAV_ONLY.with_defence(**FULL)
    clean = _lockstep(cfg, Adversary)
    spoof = _lockstep(cfg, GeoSpoof)
    assert _pl(clean) == _pl(spoof)
    # with position_source="observation" (tvt-v1 default) L2 reads the spoofed fields
    legacy = Config().with_defence(**FULL)
    assert _pl(_lockstep(legacy, Adversary)) != _pl(_lockstep(legacy, GeoSpoof))


def test_forged_navfix_without_key_is_rejected():
    """A nav fix with an invalid HMAC, or a missing fix, makes L2 fail with reason nav_invalid."""
    cfg = NAV_ONLY.with_defence(enable_l2=True)

    def forge(fixes, slot):
        f = fixes[0]
        xy = (f.xy[0] + 20.0, f.xy[1])
        bad = hmac.new(b"not-the-key", nav_canonical(slot, 0, xy), hashlib.sha256).hexdigest()
        return [NavFix(slot, 0, xy, bad)] + list(fixes[1:])

    res = _lockstep(cfg, Adversary, seeds=(0,), hook=forge)[0]
    assert all(rep.l2.reason == "nav_invalid" and not rep.l2.passed for rep in res.reports)

    # a missing fix is also nav_invalid
    res = _lockstep(cfg, Adversary, seeds=(0,), hook=lambda f, s: list(f[1:]))[0]
    assert all(rep.l2.reason == "nav_invalid" for rep in res.reports)


def test_nav_channel_with_zero_error_reproduces_legacy_exactly():
    """With zero position error the nav channel reproduces the observation-geometry results exactly."""
    legacy = Config().with_defence(**FULL)
    nav = NAV_ONLY.with_defence(**FULL)
    from laus_did.defenses import Calibration
    calib = Calibration(cross_modal=TH, beta=legacy.defence.conc_beta)
    for adv in ("clean", "A2", "A3"):
        a = run_condition(legacy, adv, adv, range(5), calibration=calib, policy=StubPolicy(legacy))
        b = run_condition(nav, adv, adv, range(5), calibration=calib, policy=StubPolicy(nav))
        assert [r.cumulative_cost for r in a] == [r.cumulative_cost for r in b]
        assert [r.residuals for r in a] == [r.residuals for r in b]


def test_nav_error_uses_its_own_stream():
    """Nav position error draws from its own stream: arrivals and sensing noise are unchanged."""
    noisy = NAV_ONLY.with_rev1(sigma_pos_m=5.0)
    from laus_did.environment import Environment
    e0, e1 = Environment(NAV_ONLY, 3), Environment(noisy, 3)
    assert np.array_equal(e0.stream.arrivals, e1.stream.arrivals)
    assert np.array_equal(e0.stream.sensing_l, e1.stream.sensing_l)
    f0, f1 = e0.nav_fixes(), e1.nav_fixes()
    assert f0[0].xy != f1[0].xy

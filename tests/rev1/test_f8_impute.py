"""Imputation recovery (recovery="impute"), an option not used by the canonical configuration."""
from __future__ import annotations

import numpy as np

from laus_did import channel
from laus_did.config import load_config
from laus_did.defenses import Calibration, CrossModalThresholds, arrival_moments
from laus_did.environment import deployment_sensor_xy
from laus_did.policy import StubPolicy
from laus_did.runner import Trial
from laus_did.adversary import make_adversary

CANON = load_config("configs/rev1_canonical.json")
CAL = Calibration(cross_modal=CrossModalThresholds(1.8767, 0.2517, 0.2714), beta=15 / 36,
                  m_long=4)


def _run(recovery, layers):
    """One A2 trial on seed 0; also returns the geometric path loss per slot."""
    cfg = CANON.with_rev1(recovery=recovery, audit="in_memory").with_defence(**layers)
    tr = Trial(cfg, 0, "A2", make_adversary("A2", cfg), CAL)
    pol = StubPolicy(cfg)
    geo = []
    for _ in range(cfg.mission.horizon):
        geo.append(channel.best_path_loss_db(tr.env.state.uav_xy, deployment_sensor_xy(cfg),
                                             cfg.mission, cfg.channel))
        p = tr.prepare()
        tr.finish(None if p is None else pol.decide_batch([p], [tr._pending["obs"]])[0])
    return cfg, tr, geo


def test_impute_follows_the_specified_formulas():
    """Each substituted slot t carries values imputed from the last accepted slot t_a.

    q = round(max(q(t_a) - mu(t_a, t), 0) + (t - t_a) * abar), e = max(e(t_a) - drain(t_a, t), 0),
    and l = the geometric path loss; checked on more than 20 substituted slots.
    """
    cfg, tr, geo = _run("impute", dict(enable_l1=True, enable_l2=True))
    rec = tr.record
    abar, _ = arrival_moments(cfg)
    checked = 0
    for t, sub in enumerate(tr.result.substituted):
        if not sub:
            continue
        ta = max(s for s in range(t) if rec.accepted[s])
        exp_q = np.round(np.maximum(rec.carried[ta]["q"] - rec.mu_since(ta, t), 0) + (t - ta) * abar)
        exp_e = np.maximum(rec.carried[ta]["e"] - rec.drain_since(ta, t), 0)
        assert np.array_equal(rec.carried[t]["q"], exp_q)
        assert np.allclose(rec.carried[t]["e"], exp_e)
        assert np.allclose(rec.carried[t]["l"], geo[t])
        checked += 1
    assert checked > 20


def test_stale_hold_is_the_default_and_differs():
    """stale_hold is the canonical recovery; impute rejects the same slots but carries other values."""
    assert CANON.rev1.recovery == "stale_hold"
    _, a, _ = _run("stale_hold", dict(enable_l1=True, enable_l2=True))
    _, b, _ = _run("impute", dict(enable_l1=True, enable_l2=True))
    assert a.result.substituted == b.result.substituted        # same rejected slots...
    assert a.record.carried[5]["q"].tolist() != b.record.carried[5]["q"].tolist()

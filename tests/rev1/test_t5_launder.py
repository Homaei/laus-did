"""Launder trace: a rejection at t-1 followed by an injection at t.

Under anchor_mode "531ff77" (tvt-v1) the rejected slot disables the energy
checks and L3 at t, so the injection passes; anchoring on the last accepted
slot (anchor_mode "last_accepted") rejects it.
"""
from __future__ import annotations

import numpy as np

from laus_did.config import Config
from laus_did.defenses import CrossModalCheck, CrossModalThresholds, MemoryAnomalyDetector
from laus_did.observation import AgenticMemory, MemoryRecord, Observation
from laus_did.record import DefenseRecord

TH = CrossModalThresholds(1.8767, 0.2517, 0.2714)
N = 20


def _obs(slot, q, e):
    return Observation(slot=slot, queue=q.copy(), energy=e.copy(), path_loss=np.full(N, 74.0),
                       sensor_xy=np.zeros((N, 2)), uav_xy=np.zeros((3, 2)))


def _history(t):
    """Slots 0..t-2 accepted and consistent; slot t-1 rejected and substituted."""
    cfg = Config().with_rev1(record_separate=True, anchor_mode="last_accepted")
    rec = DefenseRecord(cfg)
    q = np.full(N, 20.0)
    e = np.full(N, 45.0)
    mu = np.zeros(N)
    for s in range(t - 1):
        rec.append(slot=s, obs=_obs(s, q, e), assignment=np.array([1, 3, 4]), served=mu,
                   cost=0.0, accepted_all=True, accepted_l1_l2=True, substituted=False,
                   rejections=[])
        e = e - cfg.traffic.energy_idle_j
    rec.append(slot=t - 1, obs=_obs(t - 1, q, e + cfg.traffic.energy_idle_j),   # stale copy
               assignment=np.array([1, 3, 4]), served=mu, cost=0.0, accepted_all=False,
               accepted_l1_l2=False, substituted=True, rejections=["l2:cross_modal"])
    e_true = e - cfg.traffic.energy_idle_j
    return cfg, rec, q, e_true


def test_launder_rejected_under_last_accepted():
    """With last_accepted anchoring, L2 (energy_step) and L3a reject the injection; an honest report passes."""
    t = 10
    cfg, rec, q, e_true = _history(t)
    e_hat = e_true.copy(); e_hat[5] -= 10.0
    q_hat = q.copy(); q_hat[2] += 30.0
    obs = _obs(t, q_hat, e_hat)
    v2 = CrossModalCheck(cfg, TH).check(obs, rec, None, t)
    assert not v2.passed and "energy_step" in v2.detail["failed"]
    v3 = MemoryAnomalyDetector(cfg).check_arrivals(obs, rec, t)
    assert not v3.passed and v3.reason == "l3a" and 2 in v3.detail["violations"]
    # an honest report at t passes both
    honest = _obs(t, q, e_true)
    assert CrossModalCheck(cfg, TH).check(honest, rec, None, t).passed
    assert MemoryAnomalyDetector(cfg).check_arrivals(honest, rec, t).passed


def test_launder_passes_under_531ff77():
    """Under anchor_mode 531ff77 the energy residuals are zero and L3 has no trusted anchor."""
    t = 10
    cfg = Config()                                   # anchor_mode 531ff77, defences read AgenticMemory
    mem = AgenticMemory(cfg.defence.memory_window, N)
    q = np.full(N, 20.0); e = np.full(N, 45.0)
    mem.append(MemoryRecord(slot=t - 1, queue=q, energy=e, path_loss=np.full(N, 74.0),
                            assignment=np.array([1, 3, 4]), served=np.zeros(N), cost=0.0,
                            accepted_by_l1_l2=False, substituted=True))
    e_hat = e - cfg.traffic.energy_idle_j; e_hat[5] -= 10.0
    q_hat = q.copy(); q_hat[2] += 30.0
    obs = _obs(t, q_hat, e_hat)
    r = CrossModalCheck(cfg, TH).residuals(obs, mem)
    assert r["energy_step"] == 0.0 and r["energy_cum"] == 0.0
    assert CrossModalCheck(cfg, TH).check(obs, mem).passed
    v3 = MemoryAnomalyDetector(cfg).check_arrivals(obs, mem)
    assert v3.passed and v3.reason == "no_trusted_anchor"


def test_last_accepted_equals_legacy_one_step_without_rejections():
    """Without rejections, last_accepted gives the same residuals and L3 verdict as the tvt-v1 anchors."""
    cfg_new = Config().with_rev1(record_separate=True, anchor_mode="last_accepted")
    rng = np.random.default_rng(0)
    rec = DefenseRecord(cfg_new)
    mem = AgenticMemory(5, N)
    q = rng.integers(10, 30, N).astype(float); e = np.full(N, 50.0)
    for s in range(8):
        mu = np.where(rng.random(N) < 0.15, np.minimum(24.0, q), 0.0)
        o = _obs(s, q, e)
        rec.append(slot=s, obs=o, assignment=np.array([0, 1, 2]), served=mu, cost=0.0,
                   accepted_all=True, accepted_l1_l2=True, substituted=False, rejections=[])
        mem.append(MemoryRecord(slot=s, queue=q.copy(), energy=e.copy(), path_loss=o.path_loss,
                                assignment=np.array([0, 1, 2]), served=mu, cost=0.0))
        q = np.maximum(q - mu, 0) + rng.integers(0, 5, N)
        e = np.maximum(e - 0.35 * mu - 0.05, 0) + rng.normal(0, 0.05, N)
    obs = _obs(8, q, e)
    new = CrossModalCheck(cfg_new, TH).residuals(obs, rec, None, 8)
    old = CrossModalCheck(Config().with_rev1(anchor_mode="dfbf604"), TH).residuals(obs, mem)
    assert new["energy_step"] == old["energy_step"]
    assert new["energy_cum"] == old["energy_cum"]          # full window, t_c = t - W_m
    a = MemoryAnomalyDetector(cfg_new).check_arrivals(obs, rec, 8)
    b = MemoryAnomalyDetector(Config()).check_arrivals(obs, mem)
    assert a.passed == b.passed and a.detail["max_implied"] == b.detail["max_implied"]

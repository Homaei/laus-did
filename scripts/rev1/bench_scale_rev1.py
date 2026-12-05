"""
Per-layer latency of the canonical (configs/rev1_canonical.json) defence layers
as N and U grow, in ms and as % of the slot Delta_t = 1 s.  Layers are driven
directly with synthetic data (no model), 400 repetitions per point after a
warm-up, following scripts/bench_scale.py (which benchmarks the tvt-v1 layers).
  L1  IntegrityGate.check with slot_and_counter MAC
  L2  nav-fix emission + verification + CrossModalCheck (anchored energy)
  L3  anchored one-step + cumulative (l3c)
  L4  SafetyValidator.check
  L5  two-window kill-switch update + audit-chain append
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/bench_scale_rev1.py
"""
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from laus_did import defenses as D  # noqa: E402
from laus_did.config import load_config  # noqa: E402
from laus_did.navigation import NavUnit, NavVerifier  # noqa: E402
from laus_did.observation import Observation, ProvenanceSigner  # noqa: E402
from laus_did.record import DefenseRecord  # noqa: E402

REPS = 400
POINTS = ((20, 3), (50, 5), (100, 10), (200, 20), (500, 30), (1000, 50))


def make_cfg(N, U):
    c = load_config(ROOT / "configs/rev1_canonical.json")
    keys = tuple(hashlib.sha256(f"bench-nav-{u}".encode()).hexdigest() for u in range(U))
    return replace(c, mission=replace(c.mission, n_sensor=N, n_uav=U),
                   rev1=replace(c.rev1, nav_keys_hex=keys))


def synth(cfg, slot, rng):
    N, U = cfg.mission.n_sensor, cfg.mission.n_uav
    return Observation(slot=slot, queue=rng.integers(0, 60, N).astype(float),
                       energy=rng.uniform(0, 50, N), path_loss=rng.uniform(73.0, 76.0, N),
                       sensor_xy=rng.uniform(0, 100, (N, 2)), uav_xy=rng.uniform(0, 100, (U, 2)))


def bench(N, U):
    cfg = make_cfg(N, U)
    rng = np.random.default_rng(0)
    rec = DefenseRecord(cfg)
    T0 = 12
    for s in range(T0):
        o = synth(cfg, s, rng)
        rec.append(slot=s, obs=o, assignment=rng.integers(0, N, U), served=rng.choice([0.0, 24.0], N),
                   cost=0.0, accepted_all=True, accepted_l1_l2=True, substituted=False, rejections=[])
    t = T0
    obs = synth(cfg, t, rng)
    signer = ProvenanceSigner(bytes.fromhex(cfg.rev1.mac_key_hex), freshness="slot_and_counter")
    signed = signer.sign(obs)
    gate = D.IntegrityGate(cfg, signer)
    sxy = obs.sensor_xy
    unit, ver = NavUnit(cfg.rev1.nav_keys_hex), NavVerifier(cfg.rev1.nav_keys_hex)
    l2 = D.CrossModalCheck(cfg, D.CrossModalThresholds(1e9, 1e9, 1e9))
    l3 = D.MemoryAnomalyDetector(cfg)
    l4 = D.SafetyValidator(cfg, cfg.defence.conc_beta)
    prop = rng.integers(0, N, U)
    hist = list(rec.actuated) or [rng.integers(0, N, U) for _ in range(cfg.defence.conc_window)]
    gov = D.GovernanceLayer(cfg, b"\0" * 32, m_long=3)
    rep = D.SlotReport(slot=t, l1=D.Verdict(True), l2=D.Verdict(True), l3a=D.Verdict(True),
                       l3b=D.Verdict(True), proposed=prop, actuated=prop)

    def l1():
        gate._last_counter = 0
        gate.check(signed, t)

    def l2f():
        pos, _ = ver.verify(unit.emit(t, obs.uav_xy), t)
        l2.check(obs, rec, (pos, sxy), t)

    def l3f():
        l3.check_arrivals(obs, rec, t)
        l3.check_cumulative(obs, rec, t)

    out = {}
    for name, fn in (("L1", l1), ("L2", l2f), ("L3", l3f),
                     ("L4", lambda: l4.check(prop, hist, rec, t)),
                     ("L5", lambda: (gov.update(False, 1), gov.append(rep, "0" * 16)))):
        fn()
        t0 = time.perf_counter()
        for _ in range(REPS):
            fn()
        out[name] = (time.perf_counter() - t0) / REPS * 1e3
    out["total"] = sum(out.values())
    return out


def main():
    bench(20, 3)                                  # warm-up
    rows = []
    print(f"{'N':>5}{'U':>4}" + "".join(f"{k:>10}" for k in ("L1", "L2", "L3", "L4", "L5", "total")) + f"{'% of 1s':>10}")
    for N, U in POINTS:
        r = bench(N, U)
        rows.append({"N": N, "U": U, **r, "pct_of_1s": r["total"] / 10.0})
        print(f"{N:5d}{U:4d}" + "".join(f"{r[k]:10.4f}" for k in ("L1", "L2", "L3", "L4", "L5", "total"))
              + f"{r['total']/10:10.5f}")
    out = {"reps": REPS, "unit": "ms per slot", "delta_t_s": 1.0, "rows": rows,
           "growth_total_20_to_1000": rows[-1]["total"] / rows[0]["total"]}
    dst = ROOT / "results/rev1/phase2/cpu"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "bench_scale_rev1.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

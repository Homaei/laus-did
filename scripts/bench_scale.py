#!/usr/bin/env python
"""Per-layer latency as N and U grow, eq. (17).

The layers are arithmetic over N scalar features, so the claim can be tested
without a language model: each layer is driven directly with synthetic
observations of the required size and timed in isolation.
"""
import os, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dataclasses import replace

from laus_did.config import Config
from laus_did import defenses as D
from laus_did.observation import (Observation, AgenticMemory, MemoryRecord,
                                  ProvenanceSigner)

REPS = 400
POINTS = ((20, 3), (50, 5), (100, 10), (200, 20), (500, 30), (1000, 50))


def make_cfg(N, U):
    c = Config()
    return replace(c, mission=replace(c.mission, n_sensor=N, n_uav=U))


def synth(cfg, slot, rng):
    N, U = cfg.mission.n_sensor, cfg.mission.n_uav
    side = cfg.mission.area_side_m
    return Observation(
        slot=slot,
        queue=rng.uniform(0, cfg.traffic.queue_capacity, N),
        energy=rng.uniform(0, cfg.traffic.initial_energy_j, N),
        path_loss=rng.uniform(73.0, 76.0, N),
        uav_xy=rng.uniform(0, side, (U, 2)),
        sensor_xy=rng.uniform(0, side, (N, 2)),
    )


def bench(N, U):
    cfg = make_cfg(N, U)
    rng = np.random.default_rng(0)
    W = cfg.defence.conc_window

    mem = AgenticMemory(cfg.defence.memory_window, N)
    for s in range(cfg.defence.memory_window):
        o = synth(cfg, s, rng)
        mem.append(MemoryRecord(
            slot=s, queue=o.queue, energy=o.energy, path_loss=o.path_loss,
            assignment=rng.integers(0, N, U),
            served=rng.choice([0.0, 24.0], N),
            cost=0.0, accepted_by_l1_l2=True, substituted=False))
    hist = [rng.integers(0, N, U) for _ in range(W)]
    obs = synth(cfg, cfg.defence.memory_window, rng)
    slot = cfg.defence.memory_window

    signer = ProvenanceSigner(b"k")
    signed = signer.sign(obs)
    gate = D.IntegrityGate(cfg, signer)
    xmc = D.CrossModalCheck(cfg, D.CrossModalThresholds(1e9, 1e9, 1e9))
    l3 = D.MemoryAnomalyDetector(cfg)
    l4 = D.SafetyValidator(cfg, cfg.defence.conc_beta)
    prop = rng.integers(0, N, U)

    out = {}
    for name, fn in (
        ("L1", lambda: gate.check(signed)),
        ("L2", lambda: xmc.residuals(obs, mem)),
        ("L3", lambda: l3.check_arrivals(obs, mem)),
        ("L4", lambda: l4.check(prop, hist, mem, slot)),
    ):
        fn()
        t0 = time.perf_counter()
        for _ in range(REPS):
            fn()
        out[name] = (time.perf_counter() - t0) / REPS * 1e3
    out["total"] = sum(out.values())
    return out


print(f"{'N':>5} {'U':>3} " + " ".join(f"{k:>9}" for k in
      ("L1", "L2", "L3", "L4", "total")) + f"{'%dt':>9}")
bench(20, 3)  # warm up the interpreter and the caches
rows = []
for N, U in POINTS:
    r = bench(N, U)
    rows.append((N, U, r))
    print(f"{N:5d} {U:3d} " + " ".join(f"{r[k]:9.4f}" for k in
          ("L1", "L2", "L3", "L4", "total")) + f"{r['total']/10:9.4f}")

base = rows[0][2]["total"]
print("\n--- numbers for the caption ---")
big = rows[-1]
print(f"stack growth over the sweep: x{big[2]['total']/base:.1f}")
print(f"N log N prediction:          x{(1000*math.log2(1000))/(20*math.log2(20)):.1f}")
print("L2 / (U N), microseconds:")
for N, U, r in rows:
    print(f"   N={N:5d} U={U:3d}  {r['L2']/(U*N)*1000:8.4f}")

print("\n--- LaTeX rows, paste into tab:scaling ---")
for N, U, r in rows:
    pad = "\\phantom{0}" * (4 - len(str(N)))
    upad = "\\phantom{0}" * (2 - len(str(U)))
    print(f"{pad}{N} & {upad}{U} & " +
          " & ".join(f"{r[k]:.4f}" for k in ("L1", "L2", "L3", "L4", "total")) +
          f" & {r['total']/10:.4f} \\\\")

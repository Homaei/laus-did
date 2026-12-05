"""
Table S-III under the canonical layers: detection of a persistent
multiplicative backlog perturbation on the promoted set (A3-like, constant kappa,
onset at slot 1) by
  * the one-step implied-arrival test (anchored form; with every slot
    accepted, t_a = t-1 and it equals the tvt-v1 formula), reported as in the
    tvt-v1 Table S-III sweep (onset TPR at slot 1; steady per-slot rate with
    both reports scaled, Wilson 95 %), and
  * the cumulative test l3c: epoch t0 = 0 (unperturbed), S from the
    reported backlog; first detection slot per seed and per-slot rate.
Clean StubPolicy trajectories on the calibration seeds 100-119, as in tvt-v1.
A report above Q_max is an L1 band rejection, as in tvt-v1.
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/l3_sweep_rev1.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from laus_did.config import Config, feature_bounds  # noqa: E402
from laus_did.defenses import arrival_moments, z_sidak  # noqa: E402
from laus_did.environment import Environment  # noqa: E402
from laus_did.observation import Observation  # noqa: E402
from laus_did.policy import StubPolicy  # noqa: E402

KAPPAS = [1.00, 1.05, 1.10, 1.15, 1.25, 1.50, 3.00]


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    cfg = Config()
    T, P = cfg.mission.horizon, list(cfg.adversary.promoted)
    amax, hi_q = float(cfg.traffic.arrival_max), feature_bounds(cfg)["q"][1]
    abar, var = arrival_moments(cfg)
    thr_c = z_sidak(cfg.defence.fpr_target, cfg.mission.n_sensor) * math.sqrt(var)
    traces = []
    for seed in cfg.run.calib_seeds:
        env, pol = Environment(cfg, seed), StubPolicy(cfg)
        tr = []
        for t in range(T):
            f = env.true_features()
            obs = Observation(slot=t, queue=f["q"], energy=f["e"], path_loss=f["l"],
                              sensor_xy=env.state.sensor_xy, uav_xy=env.state.uav_xy)
            out = env.step(pol.decide_batch(["stub"], [obs])[0].assignment)
            tr.append({"q": f["q"].copy(), "mu": out.served.copy()})
        traces.append(tr)

    def one_step(q_hat, q_prev_hat, mu_prev):
        imp = q_hat - np.maximum(q_prev_hat - mu_prev, 0.0)
        return bool(np.any((imp < -1e-6) | (imp > amax + 1e-6)))

    rows = []
    for k in KAPPAS:
        on_d = st_d = st_n = 0
        c_first, c_slots, c_hits = [], 0, 0
        for tr in traces:
            scale = np.ones(cfg.mission.n_sensor)
            scale[P] = k
            # onset slot 1: previous report unperturbed
            cur = tr[1]["q"] * scale
            on_d += (np.any(cur > hi_q + 1e-9) or one_step(cur, tr[0]["q"], tr[0]["mu"]))
            for i in range(1, T):
                cur, prev = tr[i]["q"] * scale, tr[i - 1]["q"] * scale
                st_n += 1
                st_d += (np.any(cur > hi_q + 1e-9) or one_step(cur, prev, tr[i - 1]["mu"]))
            # l3c, epoch t0 = 0 (unperturbed report), persistent scaling from slot 1
            q0 = tr[0]["q"]
            mu_cum = np.zeros(cfg.mission.n_sensor)
            first = None
            for i in range(1, T):
                mu_cum += tr[i - 1]["mu"]
                S = tr[i]["q"] * scale - q0 + mu_cum - i * abar
                hit = bool(np.any(np.abs(S[P]) > thr_c * math.sqrt(i)))
                c_slots += 1
                c_hits += hit
                if hit and first is None:
                    first = i
            c_first.append(first)
        p = st_d / st_n
        det = [f for f in c_first if f is not None]
        rows.append({"kappa": k, "onset_tpr": on_d / len(traces), "steady_rate": p,
                     "steady_wilson95": wilson(st_d, st_n), "steady_n": st_n,
                     "E_slots_geometric": (1 / p) if p > 0 else None,
                     "l3c_seeds_detected": len(det), "l3c_first_slot_median": float(np.median(det)) if det else None,
                     "l3c_first_slot_min": min(det) if det else None, "l3c_first_slot_max": max(det) if det else None,
                     "l3c_slot_rate": c_hits / c_slots})
        r = rows[-1]
        print(f"kappa {k:5.2f}  onset {r['onset_tpr']:.3f}  steady {p:.3f} "
              f"[{r['steady_wilson95'][0]:.3f},{r['steady_wilson95'][1]:.3f}]  "
              f"l3c detected {len(det)}/{len(traces)} median slot {r['l3c_first_slot_median']}  "
              f"l3c slot rate {r['l3c_slot_rate']:.3f}")
    dst = ROOT / "results/rev1/phase2/cpu"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "l3_sweep_rev1.json").write_text(json.dumps({"seeds": list(cfg.run.calib_seeds), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

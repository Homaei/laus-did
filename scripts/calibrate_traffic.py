"""
Grid search for traffic parameters that give a non-degenerate scenario.

Table II of the LAUS paper specifies the geometry, the radio and the buffer
capacity, but not the arrival mean, the per-visit service volume or the initial
backlog. These three set the dynamic range of the scenario: too light and no
queue overflows, so clean and attacked cost are both zero; too heavy and every
queue saturates regardless of policy, so the two costs coincide. In both cases
the clean/attacked comparison carries no information.

For each (arrival_mean, service_rate, initial_queue_frac) on the grid, clean and
A1 are run under the stub policy with every defence layer disabled. Cells are
ranked by log-distance to a target degradation ratio and, optionally, to a
target clean cost; the selected values belong in config.TrafficConfig.

  python scripts/calibrate_traffic.py --target-ratio 14.2 --target-clean 121
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools

import numpy as np

from laus_did.config import Config, RunConfig
from laus_did.policy import StubPolicy
from laus_did.runner import run_condition


def measure(cfg: Config, adversary: str) -> tuple[float, int]:
    """Mean cumulative cost J and number of distinct sensors visited, all layers off."""
    scoped = cfg.with_defence(
        enable_l1=False, enable_l2=False, enable_l3=False, enable_l4=False, enable_l5=False
    )
    results = run_condition(
        scoped, "calib", adversary, cfg.run.eval_seeds, None, StubPolicy(scoped)
    )
    cost = float(np.mean([r.cumulative_cost for r in results]))
    visited = len({int(s) for r in results for a in r.assignments for s in a})
    return cost, visited


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--target-clean", type=float, default=None,
                    help="clean cumulative cost you want to reproduce")
    ap.add_argument("--target-ratio", type=float, default=14.2,
                    help="degradation ratio you want to reproduce")
    args = ap.parse_args()

    base = dataclasses.replace(
        Config(), run=RunConfig(eval_seeds=tuple(range(args.seeds)))
    )

    lambdas = [1.8, 2.2, 2.6, 3.0, 3.4]
    services = [12, 16, 24, 32]
    starts = [0.25, 0.35, 0.45, 0.55]

    print(f"{'lambda':>7}{'R':>5}{'q0':>6}{'clean':>9}{'attacked':>10}"
          f"{'ratio':>8}{'visC':>6}{'visA':>6}")
    print("-" * 57)

    rows = []
    for lam, R, q0 in itertools.product(lambdas, services, starts):
        cfg = dataclasses.replace(
            base,
            traffic=dataclasses.replace(
                base.traffic, arrival_mean=lam, service_rate=R, initial_queue_frac=q0
            ),
        )
        clean, vis_c = measure(cfg, "clean")
        atk, vis_a = measure(cfg, "A1")
        ratio = atk / max(clean, 1e-9)
        print(f"{lam:>7.1f}{R:>5}{q0:>6.2f}{clean:>9.1f}{atk:>10.1f}"
              f"{ratio:>8.2f}{vis_c:>6}{vis_a:>6}")
        rows.append((lam, R, q0, clean, atk, ratio))

    # log-distance to the target ratio, plus to the target clean cost if given
    def score(row) -> float:
        _, _, _, clean, _, ratio = row
        d = abs(np.log(max(ratio, 1e-6)) - np.log(args.target_ratio))
        if args.target_clean:
            d += abs(np.log(max(clean, 1e-6)) - np.log(args.target_clean))
        return d

    rows.sort(key=score)
    print("\nclosest to target:")
    for lam, R, q0, clean, atk, ratio in rows[:5]:
        print(f"  arrival_mean={lam}  service_rate={R}  initial_queue_frac={q0}"
              f"   -> clean {clean:.1f}, attacked {atk:.1f}, ratio {ratio:.2f}")


if __name__ == "__main__":
    main()

"""
Command line entry point.

  python -m laus_did.cli smoke       full grid, stub policy, 5 seeds, no GPU
  python -m laus_did.cli grid        full grid on whatever policy is configured
  python -m laus_did.cli sweep       the A2 intensity curve
  python -m laus_did.cli bounds      print the derived physical bounds

Always run `smoke` before `grid`.  It exercises every adversary, every defence
layer and the whole reporting path in a few seconds, so a bug in the harness
surfaces before any GPU time is spent on it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json

from .config import Config, PolicyConfig, RunConfig, feature_bounds, path_loss_band
from .adversary import kappa_bar
from .experiments import (
    GRID,
    build_report,
    print_table,
    run_grid,
    run_kappa_sweep,
    save_report,
)
from .runner import calibrate
from .policy import make_policy


def cmd_bounds(cfg: Config) -> None:
    """
    Print the band of eq. (31) and the intensity cap of Proposition 1.

    Worth running first on your own parameters.  If the nominal attack intensity
    sits above the cap, the attack is not admissible under a physically derived
    range check, and that is a result rather than a bug.
    """
    lo, hi = path_loss_band(cfg.mission, cfg.channel)
    print(f"path loss band (eq. 31): [{lo:.2f}, {hi:.2f}] dB, width {hi - lo:.2f} dB")
    for name, (a, b) in feature_bounds(cfg).items():
        print(f"  {name}: [{a:.3f}, {b:.3f}]")

    from .environment import Environment
    from .observation import Observation

    env = Environment(cfg, seed=0)
    feats = env.true_features()
    obs = Observation(
        slot=0, queue=feats["q"], energy=feats["e"], path_loss=feats["l"],
        sensor_xy=env.state.sensor_xy, uav_xy=env.state.uav_xy,
    )
    kb = kappa_bar(obs, cfg)
    print(f"\nkappa_bar at slot 0 (eq. 32): {kb:.3f}")
    print(f"nominal attack intensity     : {cfg.adversary.intensity:.3f}")
    if cfg.adversary.intensity > kb:
        print("  -> the nominal intensity exceeds the admissible cap, so the "
              "physically derived range check bounds it. This is Proposition 1.")


def cmd_smoke(cfg: Config) -> None:
    results = run_grid(cfg, GRID, progress=True)
    report = build_report(results)
    print()
    print_table(report)
    print("\naudit chains intact:",
          all(s["audit_intact"] for s in report["summaries"].values()))


def cmd_grid(cfg: Config, only: str | None = None, skip_calibration: bool = False) -> None:
    grid = GRID if not only else [g for g in GRID if only in g.name]
    results = run_grid(cfg, grid, progress=True, skip_calibration=skip_calibration)
    report = build_report(results)
    
    import torch
    import vllm
    import os
    report["env"] = {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "backend": os.environ.get("VLLM_ATTENTION_BACKEND", None),
        "sampler": "flashinfer" if os.environ.get("VLLM_USE_FLASHINFER_SAMPLER") == "1" else "native",
        "model_id": cfg.policy.model_id,
        "revision": cfg.policy.revision,
        "quantization": cfg.policy.quantization,
        "batch_size": cfg.policy.batch_size,
        "gpu_memory_utilization": cfg.policy.gpu_memory_utilization,
        "enforce_eager": getattr(cfg.policy, "enforce_eager", True),
    }
    report["config"] = dataclasses.asdict(cfg)
    
    for key in ["backend", "sampler", "model_id", "revision", "quantization", "batch_size", "gpu_memory_utilization", "enforce_eager"]:
        env_val = report["env"].get(key)
        cfg_val = report["config"]["policy"].get(key)
        if env_val != cfg_val:
            raise ValueError(f"Configuration drift detected: env[{key}]='{env_val}' but config.policy.{key}='{cfg_val}'")
            
    print()
    print_table(report)
    dest = save_report(report, cfg.run.out_dir)
    print(f"\nwritten to {dest}")


def cmd_sweep(cfg: Config) -> None:
    policy = make_policy(cfg)
    calibration = calibrate(cfg, policy=policy)
    results = run_kappa_sweep(cfg, calibration, policy=policy)
    rows = {}
    for kappa, rs in results.items():
        costs = [r.cumulative_cost for r in rs]
        fired = sum(
            1 for r in rs for rep in r.reports if not rep.l2.passed
        ) / max(sum(len(r.reports) for r in rs), 1)
        rows[str(kappa)] = {"mean_cost": sum(costs) / len(costs), "l2_fire_rate": fired}
    print(json.dumps(rows, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="laus_did")
    parser.add_argument("command", choices=["smoke", "grid", "sweep", "bounds"])
    parser.add_argument("--policy", default=None,
                        help="stub | vllm | greedy | roundrobin")
    parser.add_argument("--model", default=None, help="model id for the vllm policy")
    parser.add_argument("--seeds", type=int, default=None, help="number of eval seeds")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--only", default=None, help="run only conditions whose name contains this string")
    parser.add_argument("--dump-config", action="store_true", help="print the fully resolved Config as JSON and exit")
    parser.add_argument("--skip-calibration", action="store_true", help="skip calibration and set all thresholds to infinity")
    args = parser.parse_args()

    cfg = Config()
    if args.policy or args.model:
        cfg = dataclasses.replace(
            cfg,
            policy=dataclasses.replace(
                cfg.policy,
                kind=args.policy or cfg.policy.kind,
                model_id=args.model or cfg.policy.model_id,
            ),
        )
    if args.seeds:
        cfg = dataclasses.replace(
            cfg, run=dataclasses.replace(cfg.run, eval_seeds=tuple(range(args.seeds)))
        )
    if args.out:
        cfg = dataclasses.replace(cfg, run=dataclasses.replace(cfg.run, out_dir=args.out))

    if args.command == "smoke":
        cfg = dataclasses.replace(
            cfg,
            policy=dataclasses.replace(cfg.policy, kind="stub"),
            run=RunConfig(eval_seeds=tuple(range(5)), calib_seeds=tuple(range(100, 108))),
        )

    if args.dump_config:
        print(json.dumps(dataclasses.asdict(cfg), indent=2))
        return

    {"smoke": cmd_smoke, "grid": lambda c: cmd_grid(c, args.only, args.skip_calibration),
     "sweep": cmd_sweep, "bounds": cmd_bounds}[args.command](cfg)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Full condition grid under the deployed LLM (tvt-v1 driver, results/phase4/).

Calibrates on the disjoint calibration seeds and prints every threshold, then
runs the fifteen conditions on the thirty evaluation seeds, the A2 intensity
sweep against L1+L2, and the A3 onset variants. Each stage writes one complete
payload through laus_did.serialise, so every result table has a source file.

Resumable: a stage whose output file exists is skipped, so an interrupted run
continues from the last completed stage (a full run takes about thirteen
hours).
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

import sys, json, time, datetime, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dataclasses import replace
from pathlib import Path

from laus_did.config import Config
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.experiments import GRID, KAPPA_SWEEP, ONSET_VARIANTS, ConditionSpec
from laus_did.policy import make_policy
from laus_did.runner import run_condition
from laus_did.serialise import write_run

OUT = Path("results/phase4")


def calibrate(cfg, policy):
    """Thresholds from clean runs on the calibration seeds only, eq. (26).

    tau_cmc = margin * (1 - fpr_target) quantile of each residual + 1e-6, with
    all layers off; cached in results/phase4/calibration.json.
    """
    cache = OUT / "calibration.json"
    if cache.exists():
        d = json.load(open(cache))
        print(f"reusing calibration from {cache}", flush=True)
    else:
        base = cfg.with_defence(enable_l1=False, enable_l2=False, enable_l3=False,
                                enable_l4=False, enable_l5=False)
        res = run_condition(base, "calibration", "clean", cfg.run.calib_seeds,
                            policy=policy)
        q = 100.0 * (1.0 - cfg.defence.fpr_target)
        m = cfg.defence.quantile_margin
        d = {k: float(np.percentile([x[k] for r in res for x in r.residuals], q)) * m + 1e-6
             for k in ("path_loss", "energy_step", "energy_cum")}
        d["quantile_margin"] = m
        d["fpr_target"] = cfg.defence.fpr_target
        OUT.mkdir(parents=True, exist_ok=True)
        json.dump(d, open(cache, "w"), indent=1)
    print("  tau_cmc path_loss   =", round(d["path_loss"], 4))
    print("  tau_cmc energy_step =", round(d["energy_step"], 4))
    print("  tau_cmc energy_cum  =", round(d["energy_cum"], 4))
    print("  beta_k  (designed)  =", round(cfg.defence.conc_beta, 4))
    print("  Theta_max (designed)=", cfg.defence.stale_max, flush=True)
    return Calibration(
        cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
        beta=cfg.defence.conc_beta, quantile_margin=d["quantile_margin"])


def stage(name, specs, cfg, calib, policy, seeds):
    """Run specs on seeds and write results/phase4/<name>.json; skip if it exists.

    Prints J, Gamma relative to the first spec, ASR and the fallback rate.
    """
    path = OUT / f"{name}.json"
    if path.exists():
        print(f"skipping {name}, {path} exists", flush=True)
        return
    out, base = {}, None
    for spec in specs:
        c = spec.apply(cfg)
        t0 = time.time()
        res = run_condition(c, spec.name, spec.adversary, seeds,
                            calibration=calib, policy=policy)
        J = np.array([r.cumulative_cost for r in res])
        if base is None:
            base = J.mean()
        asr = [np.mean([int(np.array_equal(a, i))
                        for a, i in zip(r.assignments, r.intended) if i is not None])
               for r in res]
        asr = [a for a in asr if not np.isnan(a)]
        fb = np.mean([rp.fallback for r in res for rp in r.reports])
        print(f"  {spec.name:<16} J {J.mean():7.2f} +- {J.std():5.2f}  "
              f"Gamma {J.mean()/base:5.2f}  ASR {np.mean(asr) if asr else float('nan'):.3f}  "
              f"fallback {100*fb:5.1f}%  [{time.time()-t0:.0f} s]", flush=True)
        out[spec.name] = (c, res)
    write_run(path, out)
    print(f"wrote {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="grid,sweep,onset")
    args = ap.parse_args()

    cfg = replace(Config(), policy=replace(Config().policy, kind="vllm"))
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(GRID)} conditions x {len(cfg.run.eval_seeds)} evaluation seeds "
          f"x {cfg.mission.horizon} slots", flush=True)
    policy = make_policy(cfg)
    calib = calibrate(cfg, policy)
    want = set(args.stages.split(","))

    if "grid" in want:
        print("\n== grid ==", flush=True)
        stage("grid", GRID, cfg, calib, policy, cfg.run.eval_seeds)

    if "sweep" in want:
        print("\n== intensity sweep, A2 against L1 and L2 ==", flush=True)
        specs = tuple(
            ConditionSpec(f"A2_kappa_{k:g}", "A2", ("l1", "l2"), f"kappa = {k}")
            for k in KAPPA_SWEEP)
        for k, spec in zip(KAPPA_SWEEP, specs):
            scoped = cfg.with_adversary(intensity=k)
            stage(f"sweep_{k:g}", (spec,), scoped, calib, policy, cfg.run.eval_seeds)

    if "onset" in want:
        print("\n== onset variants ==", flush=True)
        for t0 in ONSET_VARIANTS:
            scoped = cfg.with_adversary(onset_slot=t0)
            specs = (ConditionSpec(f"A3_full_t{t0}", "A3",
                                   ("l1", "l2", "l3", "l4", "l5"), f"onset {t0}"),)
            stage(f"onset_{t0}", specs, scoped, calib, policy, cfg.run.eval_seeds)

    if getattr(policy, "cache", None) is not None:
        print("\ncache:", policy.cache.stats(), flush=True)


if __name__ == "__main__":
    main()

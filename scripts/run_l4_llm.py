#!/usr/bin/env python
"""Does L4 bound the damage under the deployed LLM as it does under the stub? (tvt-v1 driver)

Under attack the stub policy concentrates service and Psi_k detects it; the LLM
substitutes sensors instead, so Psi_k does not fire and the starvation
budget Theta is the binding constraint. The effect on cost needs a closed-loop
run, since a repair changes the actuated assignment and hence the trajectory.

Conditions clean, A1_undefended, clean_L4 and A1_L4 on the calibration seeds.
Decodes are shared with the calibration run through the prompt cache up to the
first slot at which a repair changes the trajectory.
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
import sys, json, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dataclasses import replace, asdict
from laus_did.config import Config
from laus_did.experiments import ConditionSpec
from laus_did.policy import make_policy
from laus_did.runner import run_condition
from laus_did.defenses import Calibration, CrossModalThresholds

SPECS = (
    ConditionSpec("clean", "clean", (), "reference"),
    ConditionSpec("A1_undefended", "A1", (), "the PMA, undefended"),
    ConditionSpec("clean_L4", "clean", ("l4",), "defence tax of the budgets alone"),
    ConditionSpec("A1_L4", "A1", ("l4",), "bounding without detecting"),
)


def main():
    cfg = replace(Config(), policy=replace(Config().policy, kind="vllm"))
    seeds = cfg.run.calib_seeds
    print(f"beta = {cfg.defence.conc_beta:.4f}  Theta_max = {cfg.defence.stale_max}  "
          f"(k, W) = ({cfg.defence.conc_k}, {cfg.defence.conc_window})", flush=True)

    # tau_cmc from the clean calibration traces (no attacked data); unused here,
    # since no condition enables L2.
    calib = Calibration(cross_modal=CrossModalThresholds(1.8767, 0.2517, 0.2714),
                        beta=cfg.defence.conc_beta)

    policy = make_policy(cfg)
    out, base = {}, None
    for spec in SPECS:
        t0 = time.time()
        res = run_condition(spec.apply(cfg), spec.name, spec.adversary, seeds,
                            calibration=calib, policy=policy)
        J = np.array([r.cumulative_cost for r in res])
        if spec.name == "clean":
            base = J.mean()
        rep = np.mean([rp.repaired for r in res for rp in r.reports])
        conc = np.mean(["concentration" in rp.l3b.detail.get("failed", [])
                        for r in res for rp in r.reports])
        stv = np.mean(["starvation" in rp.l3b.detail.get("failed", [])
                       for r in res for rp in r.reports])
        print(f"{spec.name:<15} J {J.mean():7.2f} +- {J.std():5.2f}   "
              f"Gamma {J.mean()/base:5.2f}   repair {100*rep:5.1f}%   "
              f"conc {100*conc:5.1f}%   starv {100*stv:5.1f}%   "
              f"[{time.time()-t0:.0f} s]", flush=True)
        out[spec.name] = res

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {"config": asdict(cfg), "conditions": {
        n: [{"seed": r.seed, "cumulative_cost": r.cumulative_cost,
             "assignments": [a.tolist() for a in r.assignments],
             "psi_values": r.psi_values,
             "repaired": [bool(rp.repaired) for rp in r.reports],
             "l3b_failed": [rp.l3b.detail.get("failed", []) for rp in r.reports]}
            for r in res] for n, res in out.items()}}
    path = f"results/calib_llm/l4_{stamp}.json"
    json.dump(payload, open(path, "w"))
    print("wrote", path, flush=True)
    if getattr(policy, "cache", None) is not None:
        print("cache:", policy.cache.stats(), flush=True)


if __name__ == "__main__":
    main()

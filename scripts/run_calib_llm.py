#!/usr/bin/env python
"""Clean and A1 on the calibration seeds under the deployed LLM policy (tvt-v1 driver).

All layers are disabled. The calibrated thresholds and the Psi_k values must
come from this policy: L3 does not read the agent's decision, so stub-policy
values transfer, but Psi_k is computed on the actuated assignment and changes
with the policy. Writes per-seed costs, assignments, L2 residuals and Psi_k to
results/calib_llm/traces_<timestamp>.json.
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

import sys, json, time, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dataclasses import replace, asdict
from laus_did.config import Config
from laus_did.policy import make_policy
from laus_did.runner import run_condition
from laus_did.defenses import concentration_statistic


def main():
    cfg = Config()
    cfg = replace(cfg, policy=replace(cfg.policy, kind="vllm"))
    cfg = cfg.with_defence(enable_l1=False, enable_l2=False, enable_l3=False,
                           enable_l4=False, enable_l5=False)
    seeds = cfg.run.calib_seeds
    print(f"policy: {cfg.policy.model_id} rev {cfg.policy.revision[:8]} "
          f"variant={cfg.policy.prompt_variant} thinking={cfg.policy.enable_thinking} "
          f"budget={cfg.policy.think_budget}", flush=True)
    print(f"sensing: sigma_l={cfg.sensing.sigma_l_db} sigma_e={cfg.sensing.sigma_e_j} "
          f"band_sigma={cfg.sensing.band_sigma}", flush=True)
    print(f"concentration: k={cfg.defence.conc_k} W={cfg.defence.conc_window} "
          f"beta={cfg.defence.conc_beta:.4f}", flush=True)
    print(f"{len(seeds)} calibration seeds x {cfg.mission.horizon} slots\n", flush=True)

    policy = make_policy(cfg)
    out = {}
    for cond, adv in [("clean", "clean"), ("A1_undefended", "A1")]:
        t0 = time.time()
        res = run_condition(cfg, cond, adv, seeds, policy=policy, progress=True)
        print(f"{cond}: {time.time()-t0:.0f} s, mean J = "
              f"{np.mean([r.cumulative_cost for r in res]):.2f}", flush=True)
        out[cond] = res

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {"config": asdict(cfg), "conditions": {}}
    for cond, res in out.items():
        payload["conditions"][cond] = [{
            "seed": r.seed,
            "cumulative_cost": r.cumulative_cost,
            "per_slot_cost": r.per_slot_cost,
            "assignments": [a.tolist() for a in r.assignments],
            "residuals": r.residuals,
            "psi_values": r.psi_values,
        } for r in res]
    path = f"results/calib_llm/traces_{stamp}.json"
    json.dump(payload, open(path, "w"))
    print("wrote", path, flush=True)
    if getattr(policy, "cache", None) is not None:
        print("cache:", policy.cache.stats(), flush=True)


if __name__ == "__main__":
    main()

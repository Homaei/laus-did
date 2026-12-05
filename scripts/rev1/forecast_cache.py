"""
Forecast of the new LLM decodes (and GPU hours) that the main experiment
(scripts/rev1/phase2_run.py) needs under configs/rev1_canonical.json, given the
current memo store.

The LLM path runs in dry mode (scripts/rev1/dry.py): memo lookups only, no
decoding, store opened read-only.  Each seed runs on its own; hits are counted
until the first miss and EVERY later slot is counted as a miss (upper bound),
times (1 + K) for the policy-exact A4 driver (K = 8 probes per slot).
Thresholds: results/rev1/calibration_p1.json step1_llm; p0 and m_L from its stub
proxy (preliminary values).  The audit log is kept in memory here (it does not
affect decisions).
Writes results/rev1/forecast_cache.json.
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/forecast_cache.py
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, memo_copy, phase2_jobs, run_row  # noqa: E402
from dry import DryPolicy  # noqa: E402
from laus_did.config import load_config  # noqa: E402
from laus_did.defenses import Calibration, CrossModalThresholds  # noqa: E402

SEC_PER_DECODE = 6.1
K = 8


def main():
    store = memo_copy()
    p1 = json.load(open(ROOT / "results/rev1/calibration_p1.json"))
    cfg = load_config(ROOT / "configs/rev1_canonical.json").with_rev1(audit="in_memory")
    cfg = replace(cfg, policy=replace(cfg.policy, kind="vllm", cache_dir=str(store.parent)))
    cal = Calibration(cross_modal=CrossModalThresholds(**p1["step1_llm"]["thresholds"]),
                      beta=15 / 36, p0=p1["stub_proxy"]["p0"], m_long=p1["stub_proxy"]["m_L"])
    T = cfg.mission.horizon
    jobs = phase2_jobs(cfg)          # experiment order: A4 policy-exact last
    out = {"sec_per_decode": SEC_PER_DECODE, "m_L_used": cal.m_long, "conditions": {}}
    tot = 0
    for label, c, row in jobs:
        dry = DryPolicy(c, store)
        seeds = []
        for s in c.run.eval_seeds:
            dry.reset()
            run_row(c, row, cal, dry, [s])
            fm = dry.first_miss_slot
            bound = 0 if fm is None else (T - fm) * (1 + (K if row[4] else 0))
            seeds.append({"seed": s, "hits_before_first_miss": dry.hits, "first_miss_slot": fm,
                          "new_decodes_upper_bound": bound})
        nb = sum(x["new_decodes_upper_bound"] for x in seeds)
        tot += nb
        out["conditions"][label] = {
            "seeds_fully_cached": sum(x["first_miss_slot"] is None for x in seeds),
            "hits_before_first_miss": sum(x["hits_before_first_miss"] for x in seeds),
            "new_decodes_upper_bound": nb, "gpu_h_upper_bound": nb * SEC_PER_DECODE / 3600,
            "per_seed": seeds}
        print(f"{label:28s} cached seeds {out['conditions'][label]['seeds_fully_cached']:2d}/30  "
              f"new decodes <= {nb:5d}  GPU-h <= {nb * SEC_PER_DECODE / 3600:5.2f}", flush=True)
    calib_p0 = p1["step2_llm_dry"]["per_seed"]
    cb = sum((T - x["first_miss_slot"]) for x in calib_p0 if x["first_miss_slot"] is not None)
    out["calibration_p0_run"] = {"new_decodes_upper_bound": cb, "gpu_h_upper_bound": cb * SEC_PER_DECODE / 3600}
    out["calibration_thresholds_run"] = {"new_decodes_upper_bound": 0, "note": "600/600 hits (calibrate_p1 step 1)"}
    tot += cb
    out["total_new_decodes_upper_bound"] = tot
    out["total_gpu_h_upper_bound"] = tot * SEC_PER_DECODE / 3600
    print("calibration p0 run: new decodes <=", cb)
    print("TOTAL new decodes <=", tot, " GPU-h <=", round(tot * SEC_PER_DECODE / 3600, 2))
    (ROOT / "results/rev1/forecast_cache.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

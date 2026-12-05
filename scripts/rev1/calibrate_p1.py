"""
Preliminary calibration under configs/rev1_canonical.json, CPU only, from
cached LLM decisions.

Step 1 (thresholds): clean, every layer off, seeds 100-119, LLM decisions
replayed from results/rev1/prompts.sqlite (a copy) in cache-only mode.  With all
layers off the prompts are identical to those of the tvt-v1 calibration run
(results/phase4/calibration.json), so this replay is exact if it has no cache
miss.
Step 2 (p0, m_L): clean, L1-L4 on, L5 off, seeds 100-119.  (a) LLM dry replay
(hits until the first miss per seed; p0 over the pre-miss slots only, biased);
(b) StubPolicy proxy over all slots.  The final p0/m_L come from the full LLM
runs (scripts/rev1/phase2_run.py).
Writes results/rev1/calibration_p1.json.
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/calibrate_p1.py
"""
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, memo_copy  # noqa: E402
from dry import DryPolicy  # noqa: E402
from laus_did.config import load_config  # noqa: E402
from laus_did.defenses import Calibration, CrossModalThresholds, long_window_m  # noqa: E402
from laus_did.policy import StubPolicy, make_policy  # noqa: E402
from laus_did.runner import calibrate_rev1, run_condition  # noqa: E402

store = memo_copy()
canon = load_config(ROOT / "configs/rev1_canonical.json")
llm = replace(canon, policy=replace(canon.policy, kind="vllm", cache_dir=str(store.parent)))
out = {"store": str(store.relative_to(ROOT))}

# ---- step 1, exact LLM replay
os.environ["LAUS_CACHE_ONLY"] = "1"
pol = make_policy(llm)
off = llm.with_defence(enable_l1=False, enable_l2=False, enable_l3=False, enable_l4=False,
                       enable_l5=False)
res = run_condition(off, "calibration", "clean", llm.run.calib_seeds, policy=pol)
th = {k: float(np.percentile([x[k] for r in res for x in r.residuals], 99)) * 1.05 + 1e-6
      for k in ("path_loss", "energy_step", "energy_cum")}
legacy = json.load(open(ROOT / "results/phase4/calibration.json"))
out["step1_llm"] = {
    "thresholds": th, "legacy_thresholds": {k: legacy[k] for k in th},
    "rel_change": {k: th[k] / legacy[k] - 1 for k in th},
    "cache": pol.cache.stats(),
    "l3c_clean_slots": sum(len(r.l3c_log) for r in res),
    "l3c_clean_slot_hits": sum(bool(x["violations"]) for r in res for x in r.l3c_log)}
cal = Calibration(cross_modal=CrossModalThresholds(**th), beta=canon.defence.conc_beta)

# ---- step 2a, LLM dry replay with L1-L4 on
on = llm.with_defence(enable_l1=True, enable_l2=True, enable_l3=True, enable_l4=True,
                      enable_l5=False)
dry = DryPolicy(on, store)
pre_flags, per_seed = [], []
for s in llm.run.calib_seeds:
    dry.reset()
    r = run_condition(on, "calibration_p0", "clean", [s], calibration=cal, policy=dry)[0]
    cut = dry.first_miss_slot if dry.first_miss_slot is not None else len(r.r_flags)
    pre_flags += r.r_flags[:cut]
    per_seed.append({"seed": s, "first_miss_slot": dry.first_miss_slot, "pre_miss_slots": cut})
p0a = float(np.mean(pre_flags)) if pre_flags else float("nan")
out["step2_llm_dry"] = {"per_seed": per_seed, "seeds_with_miss": sum(x["first_miss_slot"] is not None for x in per_seed),
                        "pre_miss_slots": len(pre_flags), "pre_miss_rejections": int(sum(pre_flags)),
                        "p0_pre_miss": p0a,
                        "m_L_binomial_pre_miss": long_window_m(p0a, canon.rev1.long_window, canon.rev1.long_alpha),
                        "m_L_pre_miss": max(canon.rev1.long_min_m,
                                            long_window_m(p0a, canon.rev1.long_window, canon.rev1.long_alpha))}

# ---- step 2b, StubPolicy proxy (thresholds from its own step 1)
os.environ.pop("LAUS_CACHE_ONLY", None)
stub_cfg = replace(canon, policy=replace(canon.policy, kind="stub"))
scal, sinfo = calibrate_rev1(stub_cfg, StubPolicy(stub_cfg))
out["stub_proxy"] = sinfo
(ROOT / "results/rev1").mkdir(parents=True, exist_ok=True)
(ROOT / "results/rev1/calibration_p1.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: (v if k != "step2_llm_dry" else {kk: vv for kk, vv in v.items() if kk != "per_seed"})
                  for k, v in out.items()}, indent=1))

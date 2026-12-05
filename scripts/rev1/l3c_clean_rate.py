"""Clean false-positive rate of the cumulative test l3c on the calibration seeds 100-119.

(a) LLM trajectories: clean, every layer off (the calibration condition), replayed
    from a COPY of the memo store (cache-only); l3c is logged, not voting.
(b) StubPolicy, clean, L1-L4 on (l3c voting), last-accepted anchoring.
L2 thresholds are those of results/phase4/calibration.json.
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/l3c_clean_rate.py
"""
import json, os, shutil, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from laus_did.config import Config
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.policy import StubPolicy, make_policy
from laus_did.runner import run_condition

FLAGS = dict(record_separate=True, anchor_mode="last_accepted", l3_cumulative="on")


def rates(res):
    slots = sum(len(r.l3c_log) for r in res)
    hit_slots = sum(bool(x["violations"]) for r in res for x in r.l3c_log)
    cells = sum(int(np.sum([v is not None for v in x["S"]])) for r in res for x in r.l3c_log)
    hit_cells = sum(len(x["violations"]) for r in res for x in r.l3c_log)
    return {"slots": slots, "slots_with_l3c": hit_slots, "slot_rate": hit_slots / slots,
            "tested_sensor_slots": cells, "violating_sensor_slots": hit_cells,
            "sensor_slot_rate": hit_cells / max(cells, 1)}


out = {}
cfg = Config().with_rev1(**FLAGS)
store = ROOT / "results/rev1/prompts.sqlite"
if not store.exists():
    store.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / ".prompt_cache/prompts.sqlite", store)
os.environ["LAUS_CACHE_ONLY"] = "1"
llm = replace(cfg, policy=replace(cfg.policy, kind="vllm", cache_dir=str(store.parent)))
pol = make_policy(llm)
res = run_condition(llm, "calibration", "clean", cfg.run.calib_seeds, policy=pol)
out["llm_clean_layers_off_calib"] = {**rates(res), "cache": pol.cache.stats()}
d = json.load(open(ROOT / "results/phase4/calibration.json"))
cal = Calibration(cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
                  beta=cfg.defence.conc_beta)
stub = cfg.with_defence(enable_l1=True, enable_l2=True, enable_l3=True, enable_l4=True)
res = run_condition(stub, "clean_L1L4", "clean", cfg.run.calib_seeds, calibration=cal, policy=StubPolicy(stub))
out["stub_clean_L1_L4_calib"] = rates(res)
print(json.dumps(out, indent=1))

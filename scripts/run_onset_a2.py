"""A2 against the full stack L1-L5 with onset slots 1 and 10 (tvt-v1 driver).

Runs under the deployed vLLM policy with the thresholds of
results/phase4/calibration.json (no recalibration). Writes
results/phase4/onset_A2_<t0>.json and skips an onset whose file exists.
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
import sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataclasses import replace
from pathlib import Path
from laus_did.config import Config
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.experiments import ConditionSpec
from laus_did.policy import make_policy
from laus_did.runner import run_condition
from laus_did.serialise import write_run

OUT = Path("results/phase4")
d = json.load(open(OUT / "calibration.json"))        # reuse, do not recalibrate
calib = Calibration(
    cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
    beta=Config().defence.conc_beta, quantile_margin=d["quantile_margin"])

cfg = replace(Config(), policy=replace(Config().policy, kind="vllm"))
policy = make_policy(cfg)

for t0 in (1, 10):
    path = OUT / f"onset_A2_{t0}.json"
    if path.exists():
        print("skip", path, flush=True); continue
    scoped = cfg.with_adversary(onset_slot=t0)
    spec = ConditionSpec(f"A2_full_t{t0}", "A2",
                         ("l1", "l2", "l3", "l4", "l5"), f"onset {t0}")
    res = run_condition(spec.apply(scoped), spec.name, "A2",
                        scoped.run.eval_seeds, calibration=calib, policy=policy)
    write_run(path, {spec.name: (spec.apply(scoped), res)})
    print("wrote", path, flush=True)

"""Per-residual exceedance rates of L2 on the guard reruns (tvt-v1 diagnostic).

Reuses the thresholds in results/phase4/calibration.json and reruns, under the
deployed vLLM policy, clean with all five layers (clean_full_guard) and A2
against L1+L2 (A2_L1_L2_guard). For each condition it writes the trials to
results/phase4/<name>.json and prints, per residual and for their union, the
fraction of slots whose residual exceeds tau_cmc. configs/legacy_531ff77.json
reproduces these two files (tests/rev1/test_t8_regression.py).
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
import sys, json, collections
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
d = json.load(open(OUT / "calibration.json"))
TH = CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"])
calib = Calibration(cross_modal=TH, beta=Config().defence.conc_beta,
                    quantile_margin=d["quantile_margin"])

cfg = replace(Config(), policy=replace(Config().policy, kind="vllm"))
policy = make_policy(cfg)

def rates(res, label):
    TAU = {"path_loss": TH.path_loss, "energy_step": TH.energy_step,
           "energy_cum": TH.energy_cum}
    n = 0; br = collections.Counter(); anyf = 0
    for tr in res:
        for r in tr.residuals:
            n += 1
            f = [k for k, v in TAU.items() if r[k] > v]
            if f: anyf += 1
            for x in f: br[x] += 1
    print(f"\n=== {label}  slots={n}")
    for k in ("path_loss", "energy_step", "energy_cum"):
        print(f"    {k:12s} {br[k]/n:.4f}")
    print(f"    {'union':12s} {anyf/n:.4f}")

for name, adv in (("clean_full_guard", "clean"), ("A2_L1_L2_guard", "A2")):
    layers = ("l1","l2","l3","l4","l5") if adv == "clean" else ("l1","l2")
    spec = ConditionSpec(name, adv, layers, "post-guard check")
    res = run_condition(spec.apply(cfg), name, adv, cfg.run.eval_seeds,
                        calibration=calib, policy=policy)
    write_run(OUT / f"{name}.json", {name: (spec.apply(cfg), res)})
    rates(res, name)

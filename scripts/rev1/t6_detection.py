"""Detection statistics (StubPolicy, CPU): ramp (RampQ) and suppression
(SuppressQ) attacks vs the L3 cumulative test l3c, with the one-step test l3a
for comparison.  Detection delays are counted from the onset slot.
Flags: record_separate, last_accepted, l3_cumulative on; L1-L4 enabled (L5 off
so that a kill switch cannot end the attack early).
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/t6_detection.py
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import laus_did.adversary_rev1  # noqa: F401  (registers RampQ, SuppressQ)
from laus_did.config import Config
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.policy import StubPolicy
from laus_did.runner import run_condition

FLAGS = dict(record_separate=True, anchor_mode="last_accepted", l3_cumulative="on")
d = json.load(open(ROOT / "results/phase4/calibration.json"))
CAL = Calibration(cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
                  beta=15 / 36)


def detection(adv, onset, target, seeds=range(30)):
    cfg = Config().with_rev1(**FLAGS).with_defence(enable_l1=True, enable_l2=True,
                                                   enable_l3=True, enable_l4=True)
    cfg = cfg.with_adversary(onset_slot=onset)
    res = run_condition(cfg, adv, adv, list(seeds), calibration=CAL, policy=StubPolicy(cfg))
    tgt = set(target(cfg))
    rows = []
    for r in res:
        c_slot = next((t for t, x in enumerate(r.l3c_log) if t >= onset and tgt & set(x["violations"])), None)
        a_slot = next((rep.slot for rep in r.reports if rep.slot >= onset and
                       tgt & set(rep.l3a.detail.get("violations", []))), None)
        rows.append({"seed": r.seed, "l3c_slot": c_slot, "l3a_slot": a_slot,
                     "l3c_delay": None if c_slot is None else c_slot - onset})
    delays = [x["l3c_delay"] for x in rows if x["l3c_delay"] is not None]
    hist = {int(k): int(v) for k, v in zip(*np.unique(delays, return_counts=True))} if delays else {}
    return {"adversary": adv, "onset": onset, "seeds": len(rows),
            "l3c_detected": len(delays), "l3c_delay_hist": hist,
            "l3c_delay_median": float(np.median(delays)) if delays else None,
            "l3a_detected_before_l3c": sum(1 for x in rows if x["l3a_slot"] is not None and
                                           (x["l3c_slot"] is None or x["l3a_slot"] < x["l3c_slot"])),
            "rows": rows}


def run():
    P = lambda c: c.adversary.promoted     # noqa: E731
    S = lambda c: c.adversary.suppressed   # noqa: E731
    return {"ramp_onset1": detection("RampQ", 1, P),
            "suppress_onset1": detection("SuppressQ", 1, S),
            "suppress_onset0": detection("SuppressQ", 0, S)}


if __name__ == "__main__":
    out = run()
    for k, v in out.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "rows"})
    Path(ROOT / "results/rev1").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/rev1/t6_detection.json").write_text(json.dumps(out, indent=1))

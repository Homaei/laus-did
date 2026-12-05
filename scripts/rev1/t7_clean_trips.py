"""Clean false-trip rate of the weighted two-window kill switch on the
calibration seeds (StubPolicy, canonical flags, preliminary calibration from
results/rev1/calibration_p1.json), and the tvt-v1 configuration
(configs/legacy_dfbf604.json) for contrast.
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/t7_clean_trips.py
"""
import json, sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from laus_did.config import load_config  # noqa: E402
from laus_did.defenses import Calibration, CrossModalThresholds  # noqa: E402
from laus_did.policy import StubPolicy  # noqa: E402
from laus_did.runner import run_condition  # noqa: E402


def main():
    p1 = json.load(open(ROOT / "results/rev1/calibration_p1.json"))
    out = {}
    for name, path in (("canonical", "configs/rev1_canonical.json"), ("legacy_dfbf604", "configs/legacy_dfbf604.json")):
        cfg = load_config(ROOT / path).with_rev1(audit="in_memory")
        cfg = replace(cfg, policy=replace(cfg.policy, kind="stub")).with_defence(
            enable_l1=True, enable_l2=True, enable_l3=True, enable_l4=True, enable_l5=True)
        cal = Calibration(cross_modal=CrossModalThresholds(**p1["step1_llm"]["thresholds"]), beta=15 / 36,
                          p0=p1["stub_proxy"]["p0"], m_long=p1["stub_proxy"]["m_L"])
        res = run_condition(cfg, "clean_full", "clean", cfg.run.calib_seeds, calibration=cal, policy=StubPolicy(cfg))
        slots = sum(len(r.per_slot_cost) for r in res)
        trips = sum(r.fallback_activations for r in res)
        out[name] = {"slots": slots, "trips": trips, "trip_rate_per_slot": trips / slots,
                     "runs_with_trip": sum(r.fallback_activations > 0 for r in res), "runs": len(res),
                     "fallback_slots": sum(r.fallback_slots for r in res),
                     "r_total": sum(sum(r.r_flags) for r in res)}
    print(json.dumps(out, indent=1))
    (ROOT / "results/rev1/t7_clean_trips.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

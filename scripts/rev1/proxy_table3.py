"""
CPU proxy of the 16 Table-III rows with StubPolicy (proxies only: the LLM is
replaced by the reference ranker), seeds 0-29, under
  "legacy"    = configs/legacy_dfbf604.json (the tvt-v1 implementation) with
                results/phase4/calibration.json
  "canonical" = configs/rev1_canonical.json with thresholds from
                results/rev1/calibration_p1.json step1_llm and p0/m_L from its
                stub_proxy (preliminary values; scripts/rev1/phase2_run.py
                recalibrates with the LLM).
Also records the per-layer CPU latency of the canonical clean-defended row.
Writes results/rev1/proxy/table3_proxy.json.
Usage: PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python scripts/rev1/proxy_table3.py
"""
import datetime
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ABLATIONS, ROOT, TABLE3, run_row  # noqa: E402
from laus_did.config import load_config  # noqa: E402
from laus_did.defenses import Calibration, CrossModalThresholds  # noqa: E402
from laus_did.metrics import attack_success_rate, attack_success_rate_ordered, run_counters  # noqa: E402
from laus_did.policy import StubPolicy  # noqa: E402


def main():
    """Guarded: the external audit writer uses the spawn start method, which
    re-imports this module in the child process."""
    SEEDS = list(range(30))
    tag = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    p1 = json.load(open(ROOT / "results/rev1/calibration_p1.json"))
    leg = json.load(open(ROOT / "results/phase4/calibration.json"))

    configs = {
        "legacy": (load_config(ROOT / "configs/legacy_dfbf604.json"),
                   Calibration(cross_modal=CrossModalThresholds(leg["path_loss"], leg["energy_step"], leg["energy_cum"]),
                               beta=15 / 36)),
        "canonical": (load_config(ROOT / "configs/rev1_canonical.json").with_rev1(
                          audit_dir=f"results/rev1/proxy/audit_{tag}"),
                      Calibration(cross_modal=CrossModalThresholds(**p1["step1_llm"]["thresholds"]),
                                  beta=15 / 36, p0=p1["stub_proxy"]["p0"], m_long=p1["stub_proxy"]["m_L"])),
    }

    out = {"tag": tag, "seeds": SEEDS, "policy": "stub", "rows": {}}
    for which, (cfg, cal) in configs.items():
        cfg = replace(cfg, policy=replace(cfg.policy, kind="stub"))
        clean_mean = None
        for row in TABLE3 + (ABLATIONS if which == "canonical" else []):
            res, probes = run_row(cfg, row, cal, StubPolicy(cfg), SEEDS)
            J = np.array([r.cumulative_cost for r in res])
            if row[1] == "clean":
                clean_mean = J.mean()
            reasons = Counter()
            for r in res:
                reasons.update(run_counters(r)["rejections_by_reason"])
            slots = sum(len(r.per_slot_cost) for r in res)
            entry = {"mean_J": float(J.mean()), "sd": float(J.std(ddof=1)),
                     "gamma": float(J.mean() / clean_mean),
                     "asr_sorted": attack_success_rate(res), "asr_ordered": attack_success_rate_ordered(res),
                     "fallback_pct": 100 * sum(r.fallback_slots for r in res) / slots,
                     "r_total": int(sum(sum(r.r_flags) for r in res)),
                     "short_trips": int(sum(r.short_trips for r in res)),
                     "long_trips": int(sum(r.long_trips for r in res)),
                     "activations": int(sum(r.fallback_activations for r in res)),
                     "qcheck_stale_slots": int(sum(r.qcheck_stale_slots for r in res)),
                     "rejections_by_reason": dict(reasons),
                     "audit_ok": (all(r.audit_ok for r in res) if "l5" in row[3] else None),
                     "probe_decodes": probes}
            if which == "canonical" and row[1] == "clean_full":
                lat = {k: float(np.mean([d[k] for r in res for d in r.layer_latency_ms]))
                       for k in ("l1", "l2", "l3", "l4", "l5")}
                out["latency_ms_canonical_clean_full"] = {**lat, "total": sum(lat.values()),
                                                          "pct_of_1s": {k: v / 10 for k, v in lat.items()}}
            out["rows"].setdefault(row[0], {})[which] = entry
            print(f"{which:9s} {row[0]:20s} J {J.mean():7.2f} Gamma {J.mean()/clean_mean:5.2f} "
                  f"fb {entry['fallback_pct']:5.1f}% r {entry['r_total']:4d} act {entry['activations']:3d} "
                  f"q>3 {entry['qcheck_stale_slots']:4d} audit {entry['audit_ok']}", flush=True)

    dst = ROOT / "results/rev1/proxy"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "table3_proxy.json").write_text(json.dumps(out, indent=1))
    print("latency", out["latency_ms_canonical_clean_full"])


if __name__ == "__main__":
    main()

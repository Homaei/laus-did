"""
Cache-only replay of stored rev1 conditions (CPU, no GPU, no model weights).

For every condition file given, the stored resolved config is rebuilt
(laus_did.config.config_from_dict), the policy is pointed at the memo store
results/rev1/prompts.sqlite with LAUS_CACHE_ONLY=1 (a missing prompt raises
instead of decoding), the audit chain is written to <out>/audit, and the
condition is rerun on the evaluation seeds with results/rev1/calibration.json.
The replayed per-trial fields are compared with the stored ones.

A4 policy-exact files (condition name starting with "A4_batched") are replayed
with scripts/rev1/common.py:run_policy_exact_resumable (K = 8), checkpoints in
<out>/ckpt.

Usage:
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 venv-py312/bin/python \
      scripts/rev1/replay_cache_only.py --out <empty dir> <condition.json> [...]
Exit code 0 iff every replay is identical in every compared field.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, run_policy_exact_resumable  # noqa: E402

FIELDS = ("cumulative_cost", "per_slot_cost", "assignments", "intended", "proposed", "verdicts", "causes",
          "residuals", "adversary_active", "substituted", "psi_values", "theta_values", "l3c_log", "r_flags",
          "qcheck_age", "fallback_slots", "fallback_activations")
PREFIX = (("DutyA2", "DutyA2"), ("Amem", "Amem"), ("clean", "clean"),
          ("A1", "A1"), ("A2", "A2"), ("A3", "A3"), ("A4", "A4"))


def adversary_of(name: str) -> str:
    for p, a in PREFIX:
        if name.startswith(p):
            return a
    raise ValueError(f"cannot infer the adversary of {name}")


def load_calibration():
    from laus_did.defenses import Calibration, CrossModalThresholds
    d = json.load(open(ROOT / "results/rev1/calibration.json"))
    return Calibration(cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
                       beta=15 / 36, quantile_margin=d["quantile_margin"], p0=d["p0"], m_long=d["m_L"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    from laus_did.config import config_from_dict
    from laus_did.policy import make_policy
    from laus_did.runner import run_condition
    from laus_did.serialise import trial_payload

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["LAUS_CACHE_ONLY"] = "1"
    store = ROOT / "results/rev1/prompts.sqlite"
    if not store.exists():
        sys.exit(f"memo store not found: {store}")
    cal = load_calibration()
    policy, report, ok_all = None, {}, True
    for f in a.files:
        d = json.load(open(f))["conditions"]
        for name, cond in d.items():
            cfg = config_from_dict(cond["config"])
            cfg = replace(cfg, policy=replace(cfg.policy, kind="vllm", cache_dir=str(store.parent)),
                          rev1=replace(cfg.rev1, audit_dir=str(out / "audit")))
            if policy is None:
                policy = make_policy(cfg)
            seeds = list(cfg.run.eval_seeds)
            s0 = dict(policy.cache.stats())
            if name.startswith("A4_batched"):
                new, _, _ = run_policy_exact_resumable(cfg, name, seeds, cal, policy, out / "ckpt" / name)
            else:
                res = run_condition(cfg, name, adversary_of(name), seeds, calibration=cal, policy=policy)
                new = [trial_payload(r) for r in res]
            new = json.loads(json.dumps(new))
            s1 = policy.cache.stats()
            old = cond["trials"]
            diff = [k for k in FIELDS if [x.get(k) for x in new] != [x.get(k) for x in old]]
            e = {"file": str(f), "seeds": seeds, "memo_hits": s1["hits"] - s0["hits"],
                 "memo_misses": s1["misses"] - s0["misses"],
                 "cumulative_cost_stored": [x["cumulative_cost"] for x in old],
                 "cumulative_cost_replay": [x["cumulative_cost"] for x in new],
                 "per_seed_costs_identical": [x["cumulative_cost"] for x in old] == [x["cumulative_cost"] for x in new],
                 "differing_fields": diff, "audit_ok_runs": sum(bool(x.get("audit_ok")) for x in new)}
            ok_all &= not diff
            report[name] = e
            print(f"{name}: costs identical {e['per_seed_costs_identical']}, differing fields {diff}, "
                  f"memo hits {e['memo_hits']}, misses {e['memo_misses']}", flush=True)
    # evidence that no GPU stack was needed: vLLM and torch are imported lazily,
    # only on a cache miss (laus_did/policy.py), so neither should be loaded here
    report["_heavy_modules_imported"] = {m: m in sys.modules for m in ("vllm", "torch", "transformers")}
    print("heavy modules imported:", report["_heavy_modules_imported"], flush=True)
    (out / "replay_report.json").write_text(json.dumps(report, indent=1))
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()

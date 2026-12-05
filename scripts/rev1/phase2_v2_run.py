"""
Driver of the v2 experiment (rev1/prereg/PHASE2.md, addendum 2026-12-04):
canonical governance rule = rate_partial_window (configs/rev1_canonical_v2.json).
Conditions whose configuration is unchanged under v2 are reused from
results/rev1/phase2/conditions/; the rest are run anew.

  verify  build results/rev1/phase2_v2/manifest.json: for every reused
          condition of results/rev1/phase2/ compare the stored resolved
          config with the one v2 would produce (sha256 of the canonical JSON; for conditions without L5 also
          with the L5-only fields normalised) and, for conditions without L5,
          replay them under v2 from the memo store in cache-only mode and compare
          every stored field.
  run     the v2 runs (condition names suffixed "__v2", outputs in
          results/rev1/phase2_v2/conditions/, audit files under
          results/rev1/audit/<name>__v2/), A4 policy-exact last with per-seed
          checkpoints.  Existing outputs are skipped; audit files of an
          unfinished condition are renamed to *.partial.
Usage: venv-py312/bin/python scripts/rev1/phase2_v2_run.py verify|run
"""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FULL, ROOT, memo_copy, run_policy_exact_resumable  # noqa: E402

P1 = ROOT / "results/rev1/phase2/conditions"
OUT = ROOT / "results/rev1/phase2_v2"
L5_ONLY = ("l5_rule", "long_window", "long_alpha", "long_min_m", "audit", "audit_dir")

# (label, stored condition in results/rev1/phase2/conditions/, adversary, layers, kappa)
REUSE = [
    ("Clean undefended", "clean", "clean", (), None),
    ("A1 undefended", "A1_undefended", "A1", (), None),
    ("A1 L1", "A1_L1", "A1", ("l1",), None),
    ("A1 L4", "A1_L4", "A1", ("l4",), None),
    ("A1 L1,L4", "A1_L1_L4", "A1", ("l1", "l4"), None),
    ("A2 L1", "A2_L1", "A2", ("l1",), None),
    ("A2 L1,L2", "A2_L1_L2", "A2", ("l1", "l2"), None),
    ("A3 L1,L2", "A3_L1_L2", "A3", ("l1", "l2"), None),
    ("A3 L1-L5", "A3_full_rate_rule", "A3", FULL, None),
    ("A4 surrogate L1-L5", "A4_full_rate_rule", "A4", FULL, None),
    ("Duty A2 L1-L5", "DutyA2_full_rate_rule", "DutyA2", FULL, None),
] + [(f"A2 kappa {k:g}", f"A2_kappa_{k:g}", "A2", ("l1", "l2"), float(k))
     for k in (1, 1.01, 1.02, 1.0262, 1.05, 1.2, 1.5, 3)]

# (label, v2 condition name, adversary, layers, onset, policy_exact)
RUN = [
    ("A1 L1,L5", "A1_L1_L5__v2", "A1", ("l1", "l5"), None, False),
    ("A2 L1,L2,L5", "A2_L1_L2_L5__v2", "A2", ("l1", "l2", "l5"), None, False),
    ("A2 L1-L5", "A2_full__v2", "A2", FULL, None, False),
    ("A_mem L1-L5", "Amem_full__v2", "Amem", FULL, None, False),
    ("Clean defended", "clean_full__v2", "clean", FULL, None, False),
    ("A2 L1-L5 onset t=10", "A2_full_t10__v2", "A2", FULL, 10, False),
    ("A3 L1-L5 onset t=10", "A3_full_t10__v2", "A3", FULL, 10, False),
    ("Duty A2 undefended", "DutyA2_undefended__v2", "DutyA2", (), None, False),
    ("A4 policy-exact", "A4_batched__v2", "A4", FULL, None, True),
]

# weighted-rule ablation rows (stored in results/rev1/phase2/conditions/)
WEIGHTED = {"A3": "A3_full", "A4 surrogate": "A4_full", "A4 policy-exact": "A4_batched",
            "Duty A2": "DutyA2_full", "Clean defended": "clean_full"}


def v2_cfg():
    from laus_did.config import load_config
    cfg = load_config(ROOT / "configs/rev1_canonical_v2.json")
    store = memo_copy()
    return replace(cfg, policy=replace(cfg.policy, kind="vllm", cache_dir=str(store.parent)))


def resolved(cfg, name, adv, layers, kappa=None, onset=None):
    from laus_did.experiments import ConditionSpec
    c = ConditionSpec(name, adv, layers).apply(cfg)
    if kappa is not None:
        c = c.with_adversary(intensity=kappa)
    if onset is not None:
        c = c.with_adversary(onset_slot=onset)
    return c


def cfg_hash(d: dict, normalise_l5: bool = False) -> str:
    d = json.loads(json.dumps(d))
    if normalise_l5:
        for k in L5_ONLY:
            d["rev1"][k] = None
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def log(msg):
    line = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    with open(OUT / "logs/phase2_v2.log", "a") as fh:
        fh.write(line + "\n")


def load_calibration():
    from laus_did.defenses import Calibration, CrossModalThresholds
    d = json.load(open(ROOT / "results/rev1/calibration.json"))
    return Calibration(cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
                       beta=15 / 36, quantile_margin=d["quantile_margin"], p0=d["p0"], m_long=d["m_L"])


def stage_verify():
    from laus_did.policy import make_policy
    from laus_did.runner import run_condition
    from laus_did.serialise import trial_payload
    cfg = v2_cfg()
    cal = load_calibration()
    os.environ["LAUS_CACHE_ONLY"] = "1"
    policy = make_policy(cfg)
    rows = {}
    keys = ("cumulative_cost", "per_slot_cost", "assignments", "intended", "proposed", "verdicts",
            "causes", "residuals", "adversary_active", "substituted", "psi_values", "theta_values",
            "l3c_log", "r_flags", "qcheck_age", "fallback_slots")
    for label, name, adv, layers, kappa in REUSE:
        stored = json.load(open(P1 / f"{name}.json"))["conditions"][name]
        exp = resolved(cfg, name, adv, layers, kappa)
        expd = json.loads(json.dumps(dataclasses.asdict(exp)))
        l5 = "l5" in layers
        e = {"file": str((P1 / f"{name}.json").relative_to(ROOT)), "condition": name, "reused": True,
             "raw_hash_stored": cfg_hash(stored["config"]), "raw_hash_v2": cfg_hash(expd)}
        e["raw_hash_match"] = e["raw_hash_stored"] == e["raw_hash_v2"]
        if not l5:
            e["l5_normalised_hash_match"] = cfg_hash(stored["config"], True) == cfg_hash(expd, True)
            res = run_condition(exp, name, adv, list(exp.run.eval_seeds), calibration=cal, policy=policy)
            new = [trial_payload(r) for r in res]
            diffs = [k for k in keys if [x.get(k) for x in new] != [json.loads(json.dumps(x)).get(k)
                                                                     for x in stored["trials"]]]
            e["replay_identical"] = not diffs
            e["replay_differing_fields"] = diffs
            e["accepted"] = e["l5_normalised_hash_match"] and not diffs
        else:
            e["accepted"] = e["raw_hash_match"]
        rows[label] = e
        log(f"verify {label}: raw {e['raw_hash_match']} "
            f"norm {e.get('l5_normalised_hash_match')} replay {e.get('replay_identical')} -> {e['accepted']}")
    os.environ.pop("LAUS_CACHE_ONLY")
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"written": datetime.datetime.now().isoformat(timespec="seconds"), "config": "configs/rev1_canonical_v2.json",
           "reuse": rows, "weighted_ablation": {k: str((P1 / f"{v}.json").relative_to(ROOT)) for k, v in WEIGHTED.items()},
           "run": {}}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    if not all(e["accepted"] for e in rows.values()):
        log("STOP: a reuse candidate is not identical under v2")
        sys.exit(4)


def stage_run():
    from laus_did.audit import quarantine_condition
    from laus_did.policy import make_policy
    from laus_did.runner import run_condition
    from laus_did.serialise import write_run
    cfg = v2_cfg()
    cal = load_calibration()
    policy = make_policy(cfg)
    dst = OUT / "conditions"
    dst.mkdir(parents=True, exist_ok=True)
    man = json.load(open(OUT / "manifest.json"))
    for label, name, adv, layers, onset, exact in RUN:
        out = dst / f"{name}.json"
        c = resolved(cfg, name, adv, layers, onset=onset)
        if not out.exists():
            seeds = list(c.run.eval_seeds)
            s0, t0 = dict(policy.cache.stats()), time.time()
            log(f"start {name} ({label})")
            if exact:
                payloads, probes, info = run_policy_exact_resumable(c, name, seeds, cal, policy,
                                                                    OUT / "A4_batched_ckpt", progress=True)
                out.write_text(json.dumps({"written": datetime.datetime.now().isoformat(timespec="seconds"),
                                           "label": label, "conditions": {name: {
                                               "config": dataclasses.asdict(c), "layers_active": list(layers),
                                               "trials": payloads}}, "resume": info}))
            else:
                moved = []
                if c.defence.enable_l5 and c.rev1.audit == "external_writer":
                    moved = quarantine_condition(c.rev1.audit_dir, name, seeds)
                res = run_condition(c, name, adv, seeds, calibration=cal, policy=policy)
                write_run(out, {name: (c, res)}, extra={"label": label, "quarantined": [str(m) for m in moved]})
            s1 = policy.cache.stats()
            log(f"done {name}: {time.time()-t0:.0f} s, new decodes {s1['misses']-s0['misses']}, "
                f"hits {s1['hits']-s0['hits']}")
        else:
            log(f"skip {name} (exists)")
        man["run"][label] = {"file": str(out.relative_to(ROOT)), "condition": name,
                             "config_hash": cfg_hash(json.loads(json.dumps(dataclasses.asdict(c))))}
        (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    log("v2 runs finished")


if __name__ == "__main__":
    {"verify": stage_verify, "run": stage_run}[sys.argv[1]]()

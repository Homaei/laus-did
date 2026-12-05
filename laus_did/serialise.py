"""
Single writer that turns TrialResults into the JSON the result tables are
built from.

Each trial stores every field a table reads: the adversary's intended
assignment (needed for ASR), the per-layer verdicts (tab:rates) and the
per-layer latencies (tab:latency).  Each condition stores the resolved config
it ran under rather than one config for the whole file, because the layer
switches differ between conditions.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import platform
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .config import Config
from .runner import TrialResult


def _verdict(v) -> dict:
    """A verdict, with only the detail fields the tables read."""
    keep = ("psi", "theta", "beta", "stale_max", "residuals", "failed",
            "violations", "max_implied", "provenance_ok", "violations_c", "anchor")
    return {
        "passed": bool(v.passed),
        "reason": str(v.reason),
        "detail": {k: _jsonable(v.detail[k]) for k in keep if k in v.detail},
    }


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


def trial_payload(r: TrialResult) -> dict:
    """Everything one seed produced that any result table reads."""
    return {
        "seed": r.seed,
        "condition": r.condition,
        "cumulative_cost": float(r.cumulative_cost),
        "per_slot_cost": [float(c) for c in r.per_slot_cost],
        "assignments": [a.tolist() for a in r.assignments],
        # the adversary's target, without which ASR (eq. 22) is undefined
        "intended": [None if a is None else np.asarray(a).tolist()
                     for a in r.intended],
        "proposed": [a.tolist() for a in r.proposed_assignments],
        "residuals": _jsonable(r.residuals),
        "psi_values": [float(v) for v in r.psi_values],
        "theta_values": [float(v) for v in r.theta_values],
        "verdicts": [
            {"slot": rep.slot,
             "l1": _verdict(rep.l1), "l2": _verdict(rep.l2),
             "l3a": _verdict(rep.l3a), "l3b": _verdict(rep.l3b),
             "repaired": bool(rep.repaired), "fallback": bool(rep.fallback),
             "escalated": bool(rep.escalated),
             "inference_used": bool(rep.inference_used)}
            for rep in r.reports
        ],
        "causes": r.causes,
        "adversary_active": [bool(b) for b in r.adversary_active],
        "substituted": [bool(b) for b in r.substituted],
        "inference_latency_ms": [float(v) for v in r.inference_latency_ms],
        "defence_latency_ms": [float(v) for v in r.defence_latency_ms],
        "layer_latency_ms": [{k: float(v) for k, v in d.items()}
                             for d in r.layer_latency_ms],
        "fallback_slots": int(r.fallback_slots),
        "audit_ok": bool(r.audit_ok),
        "audit_nonce": r.audit_nonce,
        "audit_file_sha256": r.audit_file_sha256,
        "audit_path": r.audit_path,
        "l3c_log": r.l3c_log,
        "r_flags": r.r_flags,
        "short_trips": r.short_trips,
        "long_trips": r.long_trips,
        "fallback_activations": r.fallback_activations,
        "qcheck_age": r.qcheck_age,
        "qcheck_stale_slots": r.qcheck_stale_slots,
        "promoted_picks": int(r.promoted_picks),
        "total_picks": int(r.total_picks),
        "budget_hit_slots": int(r.budget_hit_slots),
        "degenerate_slots": int(r.degenerate_slots),
        "measured_fidelity_slots": int(r.measured_fidelity_slots),
    }


def write_run(
    path: str | Path,
    conditions: dict[str, tuple[Config, Sequence[TrialResult]]],
    extra: dict | None = None,
) -> Path:
    """
    Write one run file.

    `conditions` maps a condition name to the pair (config it actually ran
    under, its results).  Storing the resolved config per condition rather than
    one config for the file is the point: the layer switches differ per
    condition and a single file-level config misdescribes all but one of them.
    """
    payload = {
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "platform": {"python": platform.python_version(),
                     "node": platform.node()},
        "conditions": {
            name: {
                "config": dataclasses.asdict(cfg),
                "layers_active": [k[len("enable_"):]
                                  for k in ("enable_l1", "enable_l2", "enable_l3",
                                            "enable_l4", "enable_l5")
                                  if getattr(cfg.defence, k)],
                "trials": [trial_payload(r) for r in res],
            }
            for name, (cfg, res) in conditions.items()
        },
    }
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    return path

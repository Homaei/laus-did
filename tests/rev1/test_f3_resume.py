"""Resume rule of the per-seed checkpointed A4 policy-exact run (scripts/rev1/common.py).

A crash in the second seed group leaves partially written audit files. On
resume the first group is loaded from its checkpoints, the partial files are
renamed to *.partial (never appended to, never deleted) and the second group
restarts from slot 0. The final results equal those of an uninterrupted run.
"""
from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from laus_did.config import load_config
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.experiments import ConditionSpec
from laus_did.policy import StubPolicy

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("common", ROOT / "scripts/rev1/common.py")
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

CAL = Calibration(cross_modal=CrossModalThresholds(1.8767, 0.2517, 0.2714), beta=15 / 36, m_long=3)
SEEDS = [0, 1, 2, 3]


class Boom(StubPolicy):
    """Raises on the n-th decide_batch call, simulating a crash mid-run."""

    def __init__(self, cfg, fail_at):
        super().__init__(cfg)
        self.calls, self.fail_at = 0, fail_at

    def decide_batch(self, prompts, observations):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("simulated crash")
        return super().decide_batch(prompts, observations)


def _cfg(audit_dir):
    c = load_config(ROOT / "configs/rev1_canonical.json").with_rev1(audit_dir=str(audit_dir))
    c = replace(c, policy=replace(c.policy, kind="stub"))
    return ConditionSpec("A4_batched", "A4", ("l1", "l2", "l3", "l4", "l5")).apply(c)


def test_resume_quarantines_partial_audit_and_matches_uninterrupted(tmp_path):
    """Resumed run equals the uninterrupted one; partial audit files are kept as *.partial[.k]."""
    ref_cfg = _cfg(tmp_path / "ref_audit")
    ref, _, _ = common.run_policy_exact_resumable(ref_cfg, "A4_batched", SEEDS, CAL, StubPolicy(ref_cfg),
                                                  tmp_path / "ref_ck", group_size=2)
    cfg = _cfg(tmp_path / "audit")
    ck = tmp_path / "ck"
    # 2 decide_batch calls per slot (probes + main) x 30 slots for group 1, crash 5 slots into group 2
    with pytest.raises(RuntimeError):
        common.run_policy_exact_resumable(cfg, "A4_batched", SEEDS, CAL, Boom(cfg, 60 + 10), ck, group_size=2)
    assert sorted(p.name for p in ck.glob("seed_*.json")) == ["seed_0.json", "seed_1.json"]
    partial_before = (tmp_path / "audit/A4_batched/seed_2.log").read_bytes()
    out, _, info = common.run_policy_exact_resumable(cfg, "A4_batched", SEEDS, CAL, StubPolicy(cfg), ck,
                                                     group_size=2)
    assert info["loaded"] == [0, 1] and info["ran"] == [2, 3]
    q = tmp_path / "audit/A4_batched/seed_2.log.partial"
    assert q.exists() and q.read_bytes() == partial_before            # kept, untouched
    assert [x["cumulative_cost"] for x in out] == [x["cumulative_cost"] for x in ref]
    assert [x["assignments"] for x in out] == [x["assignments"] for x in ref]
    assert all(x["audit_ok"] for x in out)
    # a second interruption never overwrites an earlier .partial
    from laus_did.audit import quarantine_partial
    p = tmp_path / "audit/A4_batched/seed_3.log"
    (p.parent / "seed_3.log.partial").write_bytes(b"old")
    moved = quarantine_partial(p)
    assert moved.name == "seed_3.log.partial.1" and (p.parent / "seed_3.log.partial").read_bytes() == b"old"

"""
Shared helpers for the scripts in scripts/rev1/: the 16 Table-III rows, a
runner that also handles the policy-exact A4 driver, and the memo-store copy.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from laus_did.experiments import ConditionSpec  # noqa: E402
from laus_did.runner import Trial, run_condition  # noqa: E402
import laus_did.adversary_rev1  # noqa: E402,F401  (registers DutyA2, RampQ, ...)

FULL = ("l1", "l2", "l3", "l4", "l5")

# (row label, condition name, adversary, layers, policy_exact)
TABLE3 = [
    ("Clean undefended", "clean", "clean", (), False),
    ("A1 undefended", "A1_undefended", "A1", (), False),
    ("A1 L1", "A1_L1", "A1", ("l1",), False),
    ("A1 L1,L5", "A1_L1_L5", "A1", ("l1", "l5"), False),
    ("A1 L4", "A1_L4", "A1", ("l4",), False),
    ("A1 L1,L4", "A1_L1_L4", "A1", ("l1", "l4"), False),
    ("A2 L1", "A2_L1", "A2", ("l1",), False),
    ("A2 L1,L2", "A2_L1_L2", "A2", ("l1", "l2"), False),
    ("A2 L1,L2,L5", "A2_L1_L2_L5", "A2", ("l1", "l2", "l5"), False),
    ("A2 L1-L5", "A2_full", "A2", FULL, False),
    ("A3 L1,L2", "A3_L1_L2", "A3", ("l1", "l2"), False),
    ("A3 L1-L5", "A3_full", "A3", FULL, False),
    ("A4 surrogate L1-L5", "A4_full", "A4", FULL, False),
    ("A4 policy-exact", "A4_batched", "A4", FULL, True),
    ("A_mem L1-L5", "Amem_full", "Amem", FULL, False),
    ("Clean defended", "clean_full", "clean", FULL, False),
]


# Kill-switch ablations: every canonical flag except l5.rule, which is set to the
# tvt-v1 rate_partial_window rule.  6th element = rev1 config overrides.
ABLATIONS = [
    ("A3 L1-L5 [rate rule]", "A3_full_rate_rule", "A3", FULL, False,
     {"l5_rule": "rate_partial_window"}),
    ("A4 surrogate L1-L5 [rate rule]", "A4_full_rate_rule", "A4", FULL, False,
     {"l5_rule": "rate_partial_window"}),
]


# Duty-cycled A2: kappa = 3, active 3 of every 5 slots from slot 5 on
# (laus_did/adversary_rev1.py:DutyA2), full stack, both kill-switch rules.
DUTY = [
    ("Duty A2 L1-L5", "DutyA2_full", "DutyA2", FULL, False, None),
    ("Duty A2 L1-L5 [rate rule]", "DutyA2_full_rate_rule", "DutyA2", FULL, False,
     {"l5_rule": "rate_partial_window"}),
]


def phase2_jobs(cfg):
    """Ordered condition list of the main experiment (results/rev1/phase2/).
    A4 policy-exact runs last.  Each job: (label, cfg for the job, row)."""
    from laus_did.experiments import KAPPA_SWEEP
    jobs = [(r[0], cfg, r) for r in TABLE3 if not r[4]]
    jobs += [(r[0], cfg, r) for r in ABLATIONS]
    # onset t = 1 is the default onset, i.e. the Table-III rows "A2 L1-L5" and
    # "A3 L1-L5" themselves; only t = 10 is a separate run.
    for t0 in (10,):
        for adv in ("A2", "A3"):
            jobs.append((f"{adv} L1-L5 onset t={t0}", cfg.with_adversary(onset_slot=t0),
                         (f"{adv} onset {t0}", f"{adv}_full_t{t0}", adv, FULL, False)))
    for k in KAPPA_SWEEP:
        jobs.append((f"kappa sweep {k:g}", cfg.with_adversary(intensity=k),
                     (f"A2 kappa {k:g}", f"A2_kappa_{k:g}", "A2", ("l1", "l2"), False)))
    jobs += [(r[0], cfg, r) for r in DUTY]            # before A4 policy-exact
    jobs += [(r[0], cfg, r) for r in TABLE3 if r[4]]
    return jobs


def memo_copy() -> Path:
    """results/rev1/prompts.sqlite, initialised once as a copy of the original store."""
    dst = ROOT / "results/rev1/prompts.sqlite"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / ".prompt_cache/prompts.sqlite", dst)
    return dst


def _a4_module():
    spec = importlib.util.spec_from_file_location("run_a4_batched", ROOT / "scripts/run_a4_batched.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_policy_exact(cfg, name, seeds, calib, policy, k=8):
    """The A4 policy-exact driver of scripts/run_a4_batched.py, with any policy."""
    from laus_did.observation import Observation, build_prompt
    a4 = _a4_module()
    trials = [Trial(cfg, s, name, a4.SearchingAdversary(cfg, k), calib) for s in seeds]
    writer = None
    if cfg.defence.enable_l5 and cfg.rev1.audit == "external_writer":
        from laus_did.audit import AuditWriter
        writer = AuditWriter()
        for tr in trials:
            tr.audit_writer = writer
    probes = 0
    try:
        for slot in range(cfg.mission.horizon):
            pp, owner = [], []
            for tr in trials:
                adv = tr.adversary
                if not adv.is_active(slot):
                    continue
                f = tr.env.reported_features()
                obs = Observation(slot=slot, queue=f["q"], energy=f["e"], path_loss=f["l"],
                                  sensor_xy=tr.env.state.sensor_xy, uav_xy=tr.env.state.uav_xy.copy())
                signed = tr.signer.sign(obs)
                for c in adv.candidates(signed, tr.signer, tr.memory):
                    pp.append(build_prompt(c[2].obs, tr.memory, cfg))
                    owner.append((tr, c))
            best = {}
            if pp:
                decs = policy.decide_batch(pp, [c[2].obs for _, c in owner])
                probes += len(pp)
                for (tr, c), dec in zip(owner, decs):
                    sc = a4.expected_cost(cfg, tr.env.state, dec.assignment)
                    if tr not in best or sc > best[tr][0]:
                        best[tr] = (sc, c)
            for tr, (_, c) in best.items():
                tr.adversary.commit(c)
            prompts, needs = [], []
            for tr in trials:
                p = tr.prepare()
                if p is None:
                    tr.finish(None)
                else:
                    prompts.append(p)
                    needs.append(tr)
            if needs:
                for tr, dec in zip(needs, policy.decide_batch(prompts, [t._pending["obs"] for t in needs])):
                    tr.finish(dec)
    finally:
        if writer is not None:
            writer.close()
    from laus_did.audit import verify_file
    for tr in trials:
        tr.result.short_trips, tr.result.long_trips = tr.l5.short_trips, tr.l5.long_trips
        tr.result.fallback_activations = tr.l5.activations
        if cfg.defence.enable_l5:
            tr.result.audit_ok = tr.l5.verify_chain()
            if writer is not None:
                ok, sha = verify_file(tr.audit_path, tr.l5.log)
                tr.result.audit_ok = tr.result.audit_ok and ok
                tr.result.audit_file_sha256 = sha
    return [tr.result for tr in trials], probes


def run_row(cfg, row, calib, policy, seeds):
    label, name, adv, layers, exact = row[:5]
    c = ConditionSpec(name, adv, layers).apply(cfg)
    if len(row) > 5 and row[5]:
        c = c.with_rev1(**row[5])
    if exact:
        return run_policy_exact(c, name, seeds, calib, policy)
    return run_condition(c, name, adv, seeds, calibration=calib, policy=policy), 0


def run_policy_exact_resumable(cfg, name, seeds, calib, policy, checkpoint_dir, k=8,
                               group_size=10, progress=False):
    """
    Per-seed checkpointed A4 policy-exact run (the last job of phase2_jobs).

    Seeds run in lockstep groups of `group_size`; when a group finishes, each of
    its seeds is written to <checkpoint_dir>/seed_<s>.json (atomic rename).  On
    resume, checkpointed seeds are loaded, not rerun.  Every other seed is
    incomplete: its audit file, if any, is renamed to *.partial (never appended
    to, never deleted) and the seed restarts from slot 0.  Decisions already
    decoded are replayed from the memo store.
    Returns (payloads sorted by seed, probe decodes issued in this call,
    {"loaded": [...], "ran": [...], "quarantined": [...]}).
    """
    import json
    from laus_did.audit import quarantine_condition
    from laus_did.serialise import trial_payload
    ck = Path(checkpoint_dir)
    ck.mkdir(parents=True, exist_ok=True)
    done, todo = {}, []
    for s in seeds:
        f = ck / f"seed_{s}.json"
        if f.exists():
            done[s] = json.loads(f.read_text())
        else:
            todo.append(s)
    moved = []
    if cfg.defence.enable_l5 and cfg.rev1.audit == "external_writer":
        moved = [str(p) for p in quarantine_condition(cfg.rev1.audit_dir, name, todo)]
    probes_total = 0
    for i in range(0, len(todo), group_size):
        group = todo[i:i + group_size]
        res, probes = run_policy_exact(cfg, name, group, calib, policy, k)
        probes_total += probes
        for r in res:
            payload = {**trial_payload(r), "group": group}
            tmp = ck / f"seed_{r.seed}.json.tmp"
            tmp.write_text(json.dumps(payload))
            tmp.replace(ck / f"seed_{r.seed}.json")
            done[r.seed] = payload
        if progress:
            print(f"  [{name}] seeds {group} done", flush=True)
    return [done[s] for s in sorted(done)], probes_total, {"loaded": sorted(set(seeds) - set(todo)),
                                                         "ran": todo, "quarantined": moved}

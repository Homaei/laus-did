"""
Driver of the main LLM experiment (GPU).  configs/rev1_canonical.json; memo
store results/rev1/prompts.sqlite (a copy; the original is never opened).

Stages (run in this order; each is resumable):
  snapshot    verify the model files against the Hub metadata, write
              results/rev1/phase2/env_snapshot.json
  latency     single-stream decision latency, batch 1, 2048-token budget,
              20 prompts; nothing is written to the memo store
  calibrate   thresholds, p0, m_L, clean l3c rate -> results/rev1/calibration.json
              STOP (exit 3) if tau_cmc differs from 1.8767 dB by more than 1 %
  conditions  scripts/rev1/common.py:phase2_jobs (A4 policy-exact last), one
              file per condition in results/rev1/phase2/conditions/; existing
              files are skipped; audit files of an unfinished condition are
              renamed to *.partial before it is rerun
Usage: venv-py312/bin/python scripts/rev1/phase2_run.py <stage> [<stage> ...]
"""
from __future__ import annotations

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
from common import ROOT, memo_copy, phase2_jobs, run_policy_exact_resumable  # noqa: E402

OUT = ROOT / "results/rev1/phase2"
REPO, REV = "Qwen/Qwen3-8B-AWQ", "4da05a8edb55c6046cce958586c33b61da07bb79"


def log(msg):
    line = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with open(OUT / "logs/phase2.log", "a") as fh:
        fh.write(line + "\n")


def base_cfg():
    from laus_did.config import load_config
    cfg = load_config(ROOT / "configs/rev1_canonical.json")
    store = memo_copy()
    return replace(cfg, policy=replace(cfg.policy, kind="vllm", cache_dir=str(store.parent)))


def stage_snapshot():
    import platform
    import subprocess
    from huggingface_hub import HfApi, snapshot_download
    path = Path(snapshot_download(REPO, revision=REV, local_files_only=True))
    info = HfApi().model_info(REPO, revision=REV, files_metadata=True)
    files, ok = [], True
    for sib in info.siblings:
        f = path / sib.rfilename
        data = f.read_bytes()
        if sib.lfs is not None:
            local, remote, kind = hashlib.sha256(data).hexdigest(), sib.lfs.sha256, "sha256"
        else:
            local = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            remote, kind = sib.blob_id, "git-blob-sha1"
        files.append({"file": sib.rfilename, "bytes": len(data), kind: local, "match": local == remote})
        ok &= local == remote
    import torch, vllm, transformers, numpy, scipy  # noqa: E401
    snap = {"written": datetime.datetime.now().isoformat(timespec="seconds"),
            "repo": REPO, "revision_requested": REV, "revision_resolved": info.sha,
            "snapshot_path": str(path), "all_hashes_match": ok, "files": files,
            "python": platform.python_version(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "vllm": vllm.__version__,
            "transformers": transformers.__version__, "numpy": numpy.__version__, "scipy": scipy.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "nvidia_smi": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                         cwd=ROOT).stdout.strip(),
            "config_sha256": hashlib.sha256((ROOT / "configs/rev1_canonical.json").read_bytes()).hexdigest(),
            "memo_store_sha256_at_start": hashlib.sha256((ROOT / "results/rev1/prompts.sqlite").read_bytes()).hexdigest()}
    (OUT / "env_snapshot.json").write_text(json.dumps(snap, indent=1))
    log(f"snapshot: revision {info.sha}, {len(files)} files, all hashes match: {ok}")
    if not ok or info.sha != REV:
        log("STOP: model files do not match the pinned revision")
        sys.exit(2)


def stage_latency(policy, cfg):
    """Latency stage: 20 prompts (clean condition, seed 0, slots 0-19, replayed
    from the store), each decoded alone (batch 1) with the full two-pass
    procedure.  Writes results/rev1/phase2/latency_p21.json."""
    import numpy as np
    from laus_did.policy import StubPolicy
    from laus_did.runner import run_condition
    prompts = []

    class Grab(StubPolicy):
        def __init__(self, c, inner):
            super().__init__(c)
            self.inner = inner

        def decide_batch(self, ps, obs):
            prompts.extend(ps)
            return self.inner.decide_batch(ps, obs)

    os.environ["LAUS_CACHE_ONLY"] = "1"
    off = cfg.with_defence(enable_l1=False, enable_l2=False, enable_l3=False, enable_l4=False, enable_l5=False)
    run_condition(off, "clean", "clean", [0], policy=Grab(off, policy))
    os.environ.pop("LAUS_CACHE_ONLY")
    policy._ensure_loaded()
    rows = []
    for p in prompts[:20]:
        wrapped = policy._chat_wrap(p)
        t0 = time.perf_counter()
        out = policy._generate_chunk([wrapped])[0]
        ms = (time.perf_counter() - t0) * 1e3
        asg = policy._sanitise(policy._parse(out[0])).tolist()
        cached = policy.cache.get(__import__("laus_did.observation", fromlist=["prompt_key"]).prompt_key(p, cfg))
        rows.append({"ms": ms, "reasoning_tokens": out[4], "hit_budget": out[1],
                     "assignment_batch1": asg, "assignment_cached_batch10": cached["assignment"] if cached else None})
    ms = np.array([r["ms"] for r in rows])
    res = {"n": len(rows), "mean_ms": float(ms.mean()), "p95_ms": float(np.percentile(ms, 95)),
           "median_ms": float(np.median(ms)), "max_ms": float(ms.max()),
           "agree_with_cached_batch10": sum(r["assignment_batch1"] == r["assignment_cached_batch10"] for r in rows),
           "rows": rows}
    (OUT / "latency_p21.json").write_text(json.dumps(res, indent=1))
    log(f"latency: mean {res['mean_ms']:.0f} ms, p95 {res['p95_ms']:.0f} ms, "
        f"agree with cached {res['agree_with_cached_batch10']}/{len(rows)}")


def stage_calibrate(policy, cfg):
    from laus_did.runner import calibrate_rev1
    t0 = time.time()
    s0 = dict(policy.cache.stats())
    cal, info = calibrate_rev1(cfg, policy)
    info.update({"written": datetime.datetime.now().isoformat(timespec="seconds"),
                 "wall_s": time.time() - t0, "cache_before": s0, "cache_after": policy.cache.stats(),
                 "tau_rel_change": info["path_loss"] / 1.8766731081328487 - 1})
    (ROOT / "results/rev1/calibration.json").write_text(json.dumps(info, indent=1))
    log(f"calibrate: tau {info['path_loss']:.4f} ({100*info['tau_rel_change']:+.3f} %), "
        f"p0 {info['p0']:.4f}, m_L {info['m_L']} (binomial {info['m_L_binomial']}), "
        f"l3c {info['l3c_clean_slot_hits']}/{info['l3c_clean_slots']}")
    if abs(info["tau_rel_change"]) > 0.01:
        log("STOP: tau_cmc changed by more than 1 %")
        sys.exit(3)


def load_calibration():
    from laus_did.defenses import Calibration, CrossModalThresholds
    d = json.load(open(ROOT / "results/rev1/calibration.json"))
    return Calibration(cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"], d["energy_cum"]),
                       beta=15 / 36, quantile_margin=d["quantile_margin"], p0=d["p0"], m_long=d["m_L"])


def stage_conditions(policy, cfg):
    from laus_did.audit import quarantine_condition
    from laus_did.experiments import ConditionSpec
    from laus_did.runner import run_condition
    from laus_did.serialise import write_run
    cal = load_calibration()
    dst = OUT / "conditions"
    dst.mkdir(parents=True, exist_ok=True)
    for label, c, row in phase2_jobs(cfg):
        _, name, adv, layers, exact = row[:5]
        out = dst / f"{name}.json"
        if out.exists():
            log(f"skip {name} (exists)")
            continue
        c2 = ConditionSpec(name, adv, layers).apply(c)
        if len(row) > 5 and row[5]:
            c2 = c2.with_rev1(**row[5])
        seeds = list(c2.run.eval_seeds)
        s0, t0 = dict(policy.cache.stats()), time.time()
        log(f"start {name} ({label})")
        if exact:
            payloads, probes, info = run_policy_exact_resumable(
                c2, name, seeds, cal, policy, OUT / "A4_batched_ckpt", progress=True)
            import dataclasses
            out.write_text(json.dumps({
                "written": datetime.datetime.now().isoformat(timespec="seconds"),
                "label": label, "conditions": {name: {"config": dataclasses.asdict(c2),
                                                       "layers_active": list(layers), "trials": payloads}},
                "probe_decodes_this_call": probes, "resume": info}))
        else:
            moved = []
            if c2.defence.enable_l5 and c2.rev1.audit == "external_writer":
                moved = quarantine_condition(c2.rev1.audit_dir, name, seeds)
            res = run_condition(c2, name, adv, seeds, calibration=cal, policy=policy)
            write_run(out, {name: (c2, res)}, extra={"label": label, "quarantined": [str(m) for m in moved]})
        s1 = policy.cache.stats()
        log(f"done {name}: {time.time()-t0:.0f} s, new decodes {s1['misses']-s0['misses']}, "
            f"hits {s1['hits']-s0['hits']}")


def main():
    stages = sys.argv[1:] or ["snapshot", "latency", "calibrate", "conditions"]
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    cfg = base_cfg()
    policy = None
    for st in stages:
        log(f"stage {st}")
        if st == "snapshot":
            stage_snapshot()
            continue
        if policy is None:
            from laus_did.policy import make_policy
            policy = make_policy(cfg)
        {"latency": stage_latency, "calibrate": stage_calibrate,
         "conditions": stage_conditions}[st](policy, cfg)
    log("all requested stages finished")


if __name__ == "__main__":
    main()

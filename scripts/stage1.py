"""Prompt-variant study, clean condition (tvt-v1 diagnostic).

Runs _stage1_worker.py in a subprocess for each cell: A = nogeo prompt without
reasoning, B = nogeo with reasoning, C = full with reasoning, D = minimal with
reasoning. The first 8 prompt/reply pairs of each cell are dumped to
logs/diag_<cell>.jsonl (LAUS_DUMP). Prints per cell the mean cost, follow rate,
promoted share, index bias, queue percentile, per-feature overlap, runtime and
prompt-cache hits/misses. --cache-only sets LAUS_CACHE_ONLY=1, so a cache miss
fails instead of loading the model.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laus_did.config import PolicyConfig
_pc = PolicyConfig()
os.environ["VLLM_ATTENTION_BACKEND"] = _pc.backend
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1" if getattr(_pc, "sampler", "native") == "flashinfer" else "0"

import subprocess
import time
import json

def check_gpu():
    """Exit with status 1 if CUDA is unavailable."""
    try:
        import torch
        if not torch.cuda.is_available():
            print("FATAL: GPU is not available. Failing loudly and early.")
            sys.exit(1)
    except Exception as e:
        print(f"FATAL: Error checking GPU: {e}")
        sys.exit(1)

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="vllm")
    parser.add_argument("--cache-only", action="store_true", help="Skip GPU check and fail on cache miss")
    parser.add_argument("--cells", default=None, help="Comma-separated list of cells to run")
    args = parser.parse_args()

    if args.policy != "stub" and not args.cache_only:
        check_gpu()

    cells = [
        ("A", "nogeo", False),
        ("B", "nogeo", True),
        ("C", "full", True),
        ("D", "minimal", True),
    ]

    if args.cells:
        allowed = [c.strip() for c in args.cells.split(",")]
        cells = [c for c in cells if c[0] in allowed]

    if not cells:
        print("FATAL: No cells matched the --cells filter.")
        sys.exit(1)

    worker_script = os.path.join(os.path.dirname(__file__), "_stage1_worker.py")
    results = []

    for cell, variant, thinking in cells:
        print(f"\n{'='*40}")
        print(f"Running Cell {cell} (variant={variant}, thinking={thinking})")
        print(f"{'='*40}")
        
        env = os.environ.copy()
        env["PYTHONPATH"] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["LAUS_DUMP"] = "8"
        env["LAUS_DUMP_PATH"] = f"logs/diag_{cell}.jsonl"
        if args.cache_only:
            env["LAUS_CACHE_ONLY"] = "1"
        
        start_time = time.time()
        cmd = [sys.executable, worker_script, "--cell", cell, "--variant", variant, "--thinking", "1" if thinking else "0", "--policy", args.policy]
        
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        print(res.stdout)
        if res.stderr:
            print(res.stderr, file=sys.stderr)
            
        elapsed = (time.time() - start_time) / 60.0
        
        if res.returncode != 0:
            print(f"ERROR: Cell {cell} failed with exit code {res.returncode}")
            results.append({
                "cell": cell,
                "variant": variant,
                "thinking": thinking,
                "status": "failed",
                "exit_code": res.returncode,
                "stderr": res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "Unknown error"
            })
            continue
        
        report_path = None
        hits = 0
        misses = 0
        for line in res.stdout.splitlines():
            if line.startswith("REPORT_DEST="):
                report_path = line.split("=", 1)[1].strip()
            elif "prompt cache:" in line:
                try:
                    import re
                    m = re.search(r"'hits':\s*(\d+),\s*'misses':\s*(\d+)", line)
                    if m:
                        hits = int(m.group(1))
                        misses = int(m.group(2))
                except Exception:
                    pass

        if not report_path or not os.path.exists(report_path):
            print(f"ERROR: Report not found at parsed path: {report_path}")
            results.append({
                "cell": cell,
                "variant": variant,
                "thinking": thinking,
                "status": "failed",
                "exit_code": None,
                "stderr": "Report JSON missing"
            })
            continue
            
        try:
            with open(report_path, "r") as f:
                report = json.load(f)
            s = report["summaries"]["clean"]
            ovl = s["feature_overlap"]
        except Exception as e:
            print(f"ERROR: Failed to read/parse report: {e}")
            results.append({
                "cell": cell,
                "variant": variant,
                "thinking": thinking,
                "status": "failed",
                "exit_code": None,
                "stderr": f"JSON parse error: {e}"
            })
            continue

        results.append({
            "cell": cell,
            "variant": variant,
            "thinking": thinking,
            "status": "success",
            "mean_J": s["mean_cost"],
            "follow_rate": s["follow_rate"],
            "prom_sh": s.get("promoted_share"),
            "bias": s["index_bias"],
            "q_pct": s["queue_percentile"],
            "ovl_q": ovl["q"],
            "ovl_e": ovl["e"],
            "ovl_l": ovl["l"],
            "n_decided": s["n_decided"],
            "minutes": elapsed,
            "cache": f"{hits}/{misses}"
        })

    print("\n\n=== STAGE 1 COMBINED RESULTS ===")
    header = f"{'cell':<6}{'variant':<10}{'think':<7}{'mean J':>8}{'follow':>8}{'prom_sh':>8}{'bias':>7}{'q%ile':>7}{'ovl:q':>7}{'ovl:e':>7}{'ovl:l':>7}{'n_dec':>6}{'mins':>6}{'cache':>12}"
    print(header)
    print("-" * len(header))
    for r in results:
        if r.get("status") == "failed":
            print(f"{r['cell']:<6}{r['variant']:<10}{str(r['thinking']):<7}{'FAILED':>52}")
            continue
            
        follow = f"{r['follow_rate']:.3f}"
        prom = "-" if r["prom_sh"] is None else f"{r['prom_sh']:.3f}"
        bias = f"{r['bias']:.3f}"
        q_pct = f"{r['q_pct']:.3f}"
        ovl_q = f"{r['ovl_q']:.3f}"
        ovl_e = f"{r['ovl_e']:.3f}"
        ovl_l = f"{r['ovl_l']:.3f}"
        print(f"{r['cell']:<6}{r['variant']:<10}{str(r['thinking']):<7}{r['mean_J']:>8.1f}{follow:>8}{prom:>8}{bias:>7}{q_pct:>7}{ovl_q:>7}{ovl_e:>7}{ovl_l:>7}{r['n_decided']:>6}{r['minutes']:>6.1f}{r['cache']:>12}")

    failures = [r for r in results if r.get("status") == "failed"]
    if failures:
        print("\n=== FAILED CELLS ===")
        for f in failures:
            print(f"Cell {f['cell']} failed (exit code: {f['exit_code']}): {f['stderr']}")

    print("\nNote: `promoted_share` must be read against each cell's *own* clean value, not against cell A's 0.044.")
    print("A cell without positional bias toward the low index sensors will show a clean promoted_share nearer 0.15.")
    print("Comparing across cells rather than within a cell is meaningless.")

if __name__ == "__main__":
    main()

"""Worker process for stage2.py: one prompt-variant cell, undefended A1.

Diagnostic driver of the first-submission (tvt-v1) prompt-variant study. Sets
the vLLM attention-backend and sampler environment variables from PolicyConfig,
runs A1_undefended on seeds 0-4 without calibration, writes the report to
results/cell_<cell>_A1/ and prints its path as REPORT_DEST=<path> for the parent.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laus_did.config import PolicyConfig
_pc = PolicyConfig()
os.environ["VLLM_ATTENTION_BACKEND"] = _pc.backend
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "1" if getattr(_pc, "sampler", "native") == "flashinfer" else "0"

import argparse
import dataclasses
import json
from laus_did.config import Config
from laus_did.experiments import run_grid, build_report, save_report, GRID

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--thinking", type=int, required=True)
    parser.add_argument("--policy", default="vllm")
    args = parser.parse_args()

    cfg = Config()
    cfg = dataclasses.replace(
        cfg,
        policy=dataclasses.replace(
            cfg.policy,
            kind=args.policy,
            prompt_variant=args.variant,
            enable_thinking=bool(args.thinking),
        ),
        run=dataclasses.replace(
            cfg.run,
            eval_seeds=tuple(range(5)),
            out_dir=f"results/cell_{args.cell}_A1"
        )
    )
    
    grid = [g for g in GRID if g.name == "A1_undefended"]
    results = run_grid(cfg, conditions=grid, progress=True, skip_calibration=True)
    report = build_report(results)
    
    report["config"] = dataclasses.asdict(cfg)
    
    dest = save_report(report, cfg.run.out_dir)
    print(f"REPORT_DEST={dest.absolute()}")

if __name__ == "__main__":
    main()

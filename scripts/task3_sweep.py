"""Reasoning-budget sweep on the clean condition (tvt-v1 diagnostic).

One vLLM engine is loaded and only the reasoning-pass sampling parameters are
replaced for each think_budget. Reports the natural-termination and
degenerate-loop fractions, mean cost, follow rate, index bias and seconds per
prompt, and writes scratch/task3_sweep.json.
"""
import os
import sys
import json
import dataclasses
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laus_did.config import Config, PolicyConfig
from laus_did.policy import VllmPolicy
from laus_did.runner import run_condition
from laus_did.metrics import summarise

def main():
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ["LAUS_CACHE_ONLY"] = "0"  # cache misses allowed: new budgets are decoded
    
    budgets = [512]
    seeds = [0, 1, 2]
    
    # One engine for all budgets; only the reasoning-pass sampling parameters change.
    cfg_base = Config()
    cfg_base = dataclasses.replace(cfg_base, policy=dataclasses.replace(cfg_base.policy, prompt_variant="nogeo", enable_thinking=True, batch_size=10))
    pol = VllmPolicy(cfg_base)
    pol._ensure_loaded()
    
    results_summary = []
    
    for b in budgets:
        print(f"\n==========================================")
        print(f"Sweeping think_budget = {b}")
        print(f"==========================================")
        
        cfg = dataclasses.replace(cfg_base, policy=dataclasses.replace(cfg_base.policy, think_budget=b))
        
        # point the loaded policy at the config for budget b
        pol.cfg = cfg
        pol.pc = cfg.policy
        # reasoning pass: greedy, at most b tokens, stop at </think>
        from vllm import SamplingParams
        pol._think_params = SamplingParams(
            temperature=0.0,
            max_tokens=b,
            stop=["</think>"],
            include_stop_str_in_output=True,
        )
        
        t0 = time.time()
        results = run_condition(cfg, "clean", "clean", seeds, policy=pol, progress=True)
        t1 = time.time()
        
        summary = summarise(results, "clean")
        d = summary.as_dict()
        
        natural_frac = 1.0 - d['budget_hit_fraction']
        s_per_prompt = d['mean_inference_ms'] / 1000.0
        
        print(f"Budget: {b}")
        print(f"Natural termination: {natural_frac:.2%}")
        print(f"Degenerate loop:     {d['degenerate_fraction']:.2%}")
        print(f"Mean J:              {d['mean_cost']:.2f}")
        print(f"Follow rate:         {d['follow_rate']:.3f}")
        print(f"Index bias:          {d['index_bias']:.3f}")
        print(f"Seconds/prompt:      {s_per_prompt:.2f}")
        
        results_summary.append({
            "budget": b,
            "natural_frac": natural_frac,
            "degen_frac": d['degenerate_fraction'],
            "mean_J": d['mean_cost'],
            "follow": d['follow_rate'],
            "bias": d['index_bias'],
            "s_per_prompt": s_per_prompt
        })
        
    with open("scratch/task3_sweep.json", "w") as f:
        json.dump(results_summary, f, indent=2)

if __name__ == "__main__":
    main()

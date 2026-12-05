"""Count distinct prompt-cache keys over the condition grid (tvt-v1 diagnostic).

Estimates LLM inference time before a full run. KeyCountingPolicy hashes the
canonical observation bytes together with the reasoning flag, the reasoning
budget and the attention backend, and returns the constant assignment [0, 1, 2],
so trajectories follow that constant schedule rather than the LLM. Prints the
distinct keys per condition and cumulatively over 30 seeds, and the implied
hours at 7.68 s per prompt.
"""
import os
import sys
import dataclasses
import hashlib
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laus_did.config import Config, PolicyConfig
from laus_did.policy import Policy, Decision
from laus_did.runner import run_condition
from laus_did.experiments import GRID

class KeyCountingPolicy(Policy):
    """Records a hash key per decision and always returns assignment [0, 1, 2]."""
    name = "keycounter"
    uses_model = False
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.global_distinct_keys = set()
        self.current_cond_distinct_keys = set()
        
    def reset_cond(self):
        self.current_cond_distinct_keys = set()
        
    def decide_batch(self, prompts, observations):
        decisions = []
        import numpy as np
        for prompt, obs in zip(prompts, observations):
            from laus_did.observation import canonical_bytes
            h = hashlib.sha256(canonical_bytes(obs))
            h.update(f"|{self.cfg.policy.enable_thinking}|{self.cfg.policy.think_budget}".encode())
            h.update(f"|{self.cfg.policy.backend}".encode())
            key = h.hexdigest()
            
            self.global_distinct_keys.add(key)
            self.current_cond_distinct_keys.add(key)
            
            asgn = np.array([0, 1, 2])
            decisions.append(Decision(assignment=asgn, latency_ms=0.0, from_cache=False, hit_budget=False, degenerated=False))
        return decisions

def main():
    cfg = Config()
    cfg = dataclasses.replace(cfg, policy=dataclasses.replace(cfg.policy, enable_thinking=True, think_budget=2048))
    
    seeds = list(range(30))
    pol = KeyCountingPolicy(cfg)
    
    print(f"{'Condition':<25} | {'Cond Keys':<10} | {'Cum. Keys':<10}")
    print("-" * 52)
    
    for cond_spec in GRID:
        pol.reset_cond()
        cond_cfg = cond_spec.apply(cfg)
        cond_name = cond_spec.name
        adv_name = cond_name.split("_")[0] if "_" in cond_name else "clean"
        
        run_condition(cond_cfg, cond_name, adv_name, seeds, policy=pol)
        
        print(f"{cond_name:<25} | {len(pol.current_cond_distinct_keys):<10} | {len(pol.global_distinct_keys):<10}")
        
    total_keys = len(pol.global_distinct_keys)
    hours = (total_keys * 7.68) / 3600
    print(f"\nTotal Cumulative Distinct Keys: {total_keys}")
    print(f"Phase 4 hours at 7.68 s/prompt: {hours:.2f} hours")

if __name__ == "__main__":
    main()

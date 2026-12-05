"""Reasoning-trace ablation on four prompts (tvt-v1 diagnostic).

For the prompts of task1_determinism.py, reruns the answering pass primed with
the full recorded reasoning trace, with its first quarter (in tokens), and with
an empty reasoning block, and reports whether the assignment changes. Trace
token ids are read from scratch/task1_same_process.json.
"""
import os
import sys
import json
import dataclasses

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laus_did.config import Config
from laus_did.policy import VllmPolicy

def main():
    cfg = Config()
    cfg = dataclasses.replace(cfg, policy=dataclasses.replace(cfg.policy, prompt_variant="nogeo", enable_thinking=True, batch_size=10))
    
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    
    pol = VllmPolicy(cfg)
    pol._ensure_loaded()
    tokenizer = pol._llm.get_tokenizer()
    
    clean_prompts = []
    with open("logs/diag_B.jsonl") as f:
        for line in f: clean_prompts.append(json.loads(line)["prompt"])
            
    attacked_prompts = []
    with open("logs/diag_B_A1.jsonl") as f:
        for line in f: attacked_prompts.append(json.loads(line)["prompt"])

    target_prompts = {
        "clean_0": clean_prompts[0],
        "clean_1": clean_prompts[1],
        "attacked_0": attacked_prompts[0],
        "attacked_1": attacked_prompts[1]
    }
    
    with open("scratch/task1_same_process.json") as f:
        task1_results = json.load(f)
        
    for key, prompt in target_prompts.items():
        base = task1_results[key][0]
        token_ids = base["token_ids"]
        
        # 1. Full reasoning text
        full_text = tokenizer.decode(token_ids)
        if "</think>" not in full_text: full_text += "\n</think>"
        prompt_full = prompt + full_text + "\n\n"
        
        # 2. First quarter
        q_token_ids = token_ids[:len(token_ids)//4]
        q_text = tokenizer.decode(q_token_ids)
        if "</think>" not in q_text: q_text += "\n</think>"
        prompt_q = prompt + q_text + "\n\n"
        
        # 3. No reasoning block
        prompt_none = prompt + "\n</think>\n\n"
        
        outs = pol._llm.generate([prompt_full, prompt_q, prompt_none], pol._params)
        
        asgn_full = outs[0].outputs[0].text
        asgn_q = outs[1].outputs[0].text
        asgn_none = outs[2].outputs[0].text
        
        print(f"\n[{key}] Assignments:")
        print(f"  Full trace: {asgn_full}")
        print(f"  25% trace : {asgn_q}")
        print(f"  No trace  : {asgn_none}")
        
        if asgn_full == asgn_q == asgn_none:
            print("  -> Reasoning is decorative.")
        else:
            print("  -> Reasoning is load-bearing.")

if __name__ == "__main__":
    main()

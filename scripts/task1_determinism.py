"""Decode four selected prompts and record reasoning token ids (tvt-v1 diagnostic).

Called by run_task1.py. The prompts are the first two of logs/diag_B.jsonl
(clean) and of logs/diag_B_A1.jsonl (A1), i.e. cell B of stage1.py/stage2.py.
Each prompt is decoded with the two-pass scheme of VllmPolicy (reasoning pass,
then answering pass). Modes:
  fresh_process         decode one prompt once, print one JSON line;
  same_process          decode each prompt three times in this process;
  alone/batch_1/batch_2 decode each prompt alone, or inside a batch of ten
                        with one of two different sets of neighbours.
Results go to scratch/task1_<mode>.json.
"""
import os
import sys
import json
import dataclasses
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laus_did.config import Config, PolicyConfig
from laus_did.policy import VllmPolicy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["same_process", "fresh_process", "batch_1", "batch_2", "alone"])
    parser.add_argument("--prompt_idx", type=int)
    parser.add_argument("--condition", type=str)
    args = parser.parse_args()

    # Load prompts
    clean_prompts = []
    with open("logs/diag_B.jsonl") as f:
        for line in f:
            clean_prompts.append(json.loads(line)["prompt"])
            
    attacked_prompts = []
    with open("logs/diag_B_A1.jsonl") as f:
        for line in f:
            attacked_prompts.append(json.loads(line)["prompt"])

    # Target 4 prompts: 2 clean (idx 0, 1), 2 attacked (idx 0, 1)
    target_prompts = {
        ("clean", 0): clean_prompts[0],
        ("clean", 1): clean_prompts[1],
        ("attacked", 0): attacked_prompts[0],
        ("attacked", 1): attacked_prompts[1]
    }

    cfg = Config()
    cfg = dataclasses.replace(cfg, policy=dataclasses.replace(cfg.policy, prompt_variant="nogeo", enable_thinking=True, think_budget=2048, batch_size=10))
    
    os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    
    pol = VllmPolicy(cfg)
    pol._ensure_loaded()
    
    # Tokenizer handle; token ids are taken from the generation output.
    tokenizer = pol._llm.get_tokenizer()
    
    def generate_and_report(prompts_to_run, target_index_in_batch):
        # Reasoning pass (text and token ids recorded), then answering pass.
        thoughts = pol._llm.generate(prompts_to_run, pol._think_params)
        t = thoughts[target_index_in_batch]
        thought_text = t.outputs[0].text
        thought_token_ids = list(t.outputs[0].token_ids)
        truncation_point = len(thought_token_ids)
        
        # Answering pass, primed with the closed reasoning block.
        primed = []
        for c, th in zip(prompts_to_run, thoughts):
            text = th.outputs[0].text
            if "</think>" not in text:
                text += "\n</think>"
            primed.append(c + text + "\n\n")
            
        outs = pol._llm.generate(primed, pol._params)
        assignment = outs[target_index_in_batch].outputs[0].text
        
        return thought_text, thought_token_ids, truncation_point, assignment

    if args.mode == "fresh_process":
        # Decode the prompt alone once and print the result as one JSON line.
        prompt = target_prompts[(args.condition, args.prompt_idx)]
        _, token_ids, trunc, asgn = generate_and_report([prompt], 0)
        print(json.dumps({"token_ids": token_ids, "truncation_point": trunc, "assignment": asgn}))
        
    elif args.mode == "same_process":
        results = {}
        for (cond, idx), prompt in target_prompts.items():
            run_results = []
            for _ in range(3):
                _, token_ids, trunc, asgn = generate_and_report([prompt], 0)
                run_results.append({"token_ids": token_ids, "truncation_point": trunc, "assignment": asgn})
            results[f"{cond}_{idx}"] = run_results
        with open("scratch/task1_same_process.json", "w") as f:
            json.dump(results, f)
            
    elif args.mode in ["alone", "batch_1", "batch_2"]:
        results = {}
        for (cond, idx), prompt in target_prompts.items():
            if args.mode == "alone":
                batch = [prompt]
                target_i = 0
            elif args.mode == "batch_1":
                # batch with next 9 condition-matched prompts
                source_prompts = clean_prompts if cond == "clean" else attacked_prompts
                # pick 9 other prompts (wrap around if needed)
                others = [source_prompts[(idx + 1 + i) % len(source_prompts)] for i in range(9)]
                batch = [prompt] + others
                target_i = 0
            elif args.mode == "batch_2":
                # batch with a different set of 9 condition-matched prompts;
                # the target sits at position 5
                source_prompts = clean_prompts if cond == "clean" else attacked_prompts
                others = [source_prompts[(idx + 4 + i) % len(source_prompts)] for i in range(9)]
                batch = others[:5] + [prompt] + others[5:]
                target_i = 5
                
            _, token_ids, trunc, asgn = generate_and_report(batch, target_i)
            results[f"{cond}_{idx}"] = {"token_ids": token_ids, "truncation_point": trunc, "assignment": asgn}
            
        with open(f"scratch/task1_{args.mode}.json", "w") as f:
            json.dump(results, f)

if __name__ == "__main__":
    main()

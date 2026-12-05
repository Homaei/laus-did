"""Decoding-determinism check of the vLLM policy (tvt-v1 diagnostic).

Drives task1_determinism.py on four prompts (two clean, two A1) and compares
the reasoning token ids and the decoded assignment across
  (i)   three repetitions in one process (read from
        scratch/task1_same_process.json),
  (ii)  three fresh processes, and
  (iii) the prompt decoded alone and inside two different batches of ten.
For each mismatch it reports the first diverging token index.
"""
import subprocess
import json
import os

def check_divergence(seq_a, seq_b):
    """First index at which two token sequences differ; -1 if identical.

    If one sequence is a prefix of the other, returns the shorter length.
    """
    if seq_a == seq_b:
        return -1
    for i, (a, b) in enumerate(zip(seq_a, seq_b)):
        if a != b:
            return i
    return min(len(seq_a), len(seq_b))

def main():
    print("Running same_process (skipping generation, using cached JSON)...")
    # Produced beforehand by: scripts/task1_determinism.py --mode same_process
    
    with open("scratch/task1_same_process.json") as f:
        same_results = json.load(f)
        
    print("\n--- Same Process Results ---")
    for key, runs in same_results.items():
        base = runs[0]
        match = True
        for i, r in enumerate(runs[1:]):
            if base["token_ids"] != r["token_ids"] or base["assignment"] != r["assignment"]:
                match = False
                div = check_divergence(base["token_ids"], r["token_ids"])
                print(f"[{key}] Repetition {i+1} diverged! Token idx {div}. Assign 1: {base['assignment']}, Assign 2: {r['assignment']}")
        if match:
            print(f"[{key}] All 3 repetitions match perfectly. Truncation: {base['truncation_point']}")

    print("\nRunning fresh processes...")
    fresh_results = {}
    for cond in ["clean", "attacked"]:
        for idx in [0, 1]:
            key = f"{cond}_{idx}"
            runs = []
            for _ in range(3):
                res = subprocess.run(
                    ["./venv/bin/python", "scripts/task1_determinism.py", "--mode", "fresh_process", "--condition", cond, "--prompt_idx", str(idx)],
                    capture_output=True, text=True
                )
                parsed_json = None
                for line in reversed(res.stdout.split('\n')):
                    if line.strip().startswith('{"token_ids"'):
                        try:
                            parsed_json = json.loads(line.strip())
                            break
                        except Exception:
                            pass
                if parsed_json:
                    runs.append(parsed_json)
                else:
                    print(f"Error in fresh_process:\nCould not find JSON output in stdout.\nSTDOUT end: {res.stdout[-1000:]}")
            fresh_results[key] = runs
            
    print("\n--- Fresh Process Results ---")
    for key, runs in fresh_results.items():
        base = runs[0]
        match = True
        for i, r in enumerate(runs[1:]):
            if base["token_ids"] != r["token_ids"] or base["assignment"] != r["assignment"]:
                match = False
                div = check_divergence(base["token_ids"], r["token_ids"])
                print(f"[{key}] Repetition {i+1} diverged! Token idx {div}. Assign 1: {base['assignment']}, Assign 2: {r['assignment']}")
        if match:
            print(f"[{key}] All 3 fresh process repetitions match perfectly. Truncation: {base['truncation_point']}")

    print("\nRunning batch variations...")
    subprocess.run(["./venv/bin/python", "scripts/task1_determinism.py", "--mode", "alone"])
    subprocess.run(["./venv/bin/python", "scripts/task1_determinism.py", "--mode", "batch_1"])
    subprocess.run(["./venv/bin/python", "scripts/task1_determinism.py", "--mode", "batch_2"])
    
    with open("scratch/task1_alone.json") as f: r_alone = json.load(f)
    with open("scratch/task1_batch_1.json") as f: r_b1 = json.load(f)
    with open("scratch/task1_batch_2.json") as f: r_b2 = json.load(f)
    
    print("\n--- Batch Variation Results ---")
    for key in r_alone:
        a = r_alone[key]
        b1 = r_b1[key]
        b2 = r_b2[key]
        
        div1 = check_divergence(a["token_ids"], b1["token_ids"])
        div2 = check_divergence(a["token_ids"], b2["token_ids"])
        div3 = check_divergence(b1["token_ids"], b2["token_ids"])
        
        if div1 == -1 and div2 == -1 and div3 == -1:
            print(f"[{key}] PERFECT MATCH across alone, batch_1, and batch_2. Assignment: {a['assignment']}")
        else:
            print(f"[{key}] DIVERGENCE FOUND.")
            if div1 != -1: print(f"  alone vs batch_1 diverged at token index {div1}")
            if div2 != -1: print(f"  alone vs batch_2 diverged at token index {div2}")
            if div3 != -1: print(f"  batch_1 vs batch_2 diverged at token index {div3}")
            print(f"  Assignments - alone: {a['assignment']}, b1: {b1['assignment']}, b2: {b2['assignment']}")
            
if __name__ == "__main__":
    main()

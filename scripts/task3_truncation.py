#!/usr/bin/env python
"""
Is the 2048-token reasoning budget a live parameter? (tvt-v1 diagnostic)

Every generation reaches the budget and is truncated, so the question is
whether the truncated tail affects the decision. Ten prompts from the deployed
configuration are decoded once; the constrained answering pass is then run on
the first 10, 25, 50, 60, 75, 90 and 100 % of each trace (in characters), and
the level from which the assignment no longer changes is reported.

Early stabilisation means the tail is degenerate repetition and the budget is
part of the policy definition; continued change means the budget is a live
parameter for the sensitivity analysis. Writes
results/task3_truncation_<timestamp>.json.
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")
import sys, json, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dataclasses import replace
from laus_did.config import Config
from laus_did.policy import VllmPolicy
from laus_did.runner import Trial
from laus_did.adversary import make_adversary

LEVELS = [0.10, 0.25, 0.50, 0.60, 0.75, 0.90, 1.00]
N_PROMPTS = 10


def collect_prompts(cfg, n):
    """Prompts from the deployed pipeline, clean condition, one per seed.

    Seed s is advanced (s mod 5) + 1 slots under a constant stub decision, so the
    prompts come from different trajectories and memory depths.
    """
    out = []
    for seed in range(n):
        tr = Trial(cfg, seed, "clean", make_adversary("clean", cfg), None)
        for _ in range(seed % 5 + 1):          # vary depth so memory blocks differ
            p = tr.prepare()
            if p is None:
                break
            tr.finish(_stub_decision(cfg))
        if p:
            out.append(p)
        if len(out) >= n:
            break
    return out[:n]


def _stub_decision(cfg):
    from laus_did.policy import Decision
    return Decision(np.arange(cfg.mission.n_uav), 0.0, True)


def main():
    cfg = replace(Config(), policy=replace(Config().policy, kind="vllm"))
    pol = VllmPolicy(cfg)
    pol._ensure_loaded()

    prompts = collect_prompts(cfg, N_PROMPTS)
    print(f"{len(prompts)} prompts, model {cfg.policy.model_id}, "
          f"think_budget {cfg.policy.think_budget}\n", flush=True)

    wrapped = [pol._chat_wrap(p) for p in prompts]
    thoughts = pol._llm.generate(wrapped, pol._think_params)
    traces, lens, fins = [], [], []
    for t in thoughts:
        traces.append(t.outputs[0].text)
        lens.append(len(t.outputs[0].token_ids))
        fins.append(t.outputs[0].finish_reason)
    print("reasoning lengths:", lens)
    print("finish reasons   :", fins, flush=True)

    # answer at each truncation level, all prompts in one batch per level
    results = {}
    for lv in LEVELS:
        primed = []
        for w, tx in zip(wrapped, traces):
            cut = tx[: max(1, int(len(tx) * lv))]
            if "</think>" not in cut:
                cut += "\n</think>"
            primed.append(w + cut + "\n\n")
        outs = pol._llm.generate(primed, pol._params)
        asg = [pol._sanitise(pol._parse(o.outputs[0].text)).tolist() for o in outs]
        results[lv] = asg
        print(f"  level {lv:4.0%}: {asg}", flush=True)

    full = results[1.00]
    print(f"\n{'level':>7}{'identical to full':>20}{'mean overlap':>15}")
    for lv in LEVELS:
        same = np.mean([a == b for a, b in zip(results[lv], full)])
        ovl = np.mean([len(set(a) & set(b)) / len(b)
                       for a, b in zip(results[lv], full)])
        print(f"{lv:7.0%}{same:20.2f}{ovl:15.3f}")

    # where does each prompt stop changing?
    print(f"\nper prompt, the earliest level from which the assignment never "
          f"changes again:")
    stable = []
    for i in range(len(prompts)):
        seq = [results[lv][i] for lv in LEVELS]
        k = len(LEVELS) - 1
        while k > 0 and seq[k - 1] == seq[-1]:
            k -= 1
        stable.append(LEVELS[k])
        print(f"  prompt {i}: {LEVELS[k]:.0%}   {seq}")
    print(f"\nmedian stabilisation level: {np.median(stable):.0%}")

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"results/task3_truncation_{stamp}.json"
    json.dump({"levels": LEVELS, "lengths": lens, "finish_reasons": fins,
               "assignments": {str(k): v for k, v in results.items()},
               "stable_from": stable}, open(path, "w"), indent=1)
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()

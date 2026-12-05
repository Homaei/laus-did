#!/usr/bin/env python
"""A4 with batched inference on the deployed model instead of a surrogate (tvt-v1 driver).

At every slot the adversary builds K candidate observations spanning the
window left open by Propositions 1 and 2, decodes all of them on the deployed
policy in one batch, scores each induced assignment by its expected one-step
cost under the public arrival and channel models, and commits the candidate
with the highest expected cost.

The policy is therefore exact, but the result remains a lower bound on A4:
eq. (19) is an expectation over zeta and alpha, which are exogenous and never
reported, so candidates are ranked under a model of the environment rather
than the realised environment, and the search is greedy per slot rather than
over the horizon.
"""
import os
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")

import sys, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from dataclasses import replace
from pathlib import Path

from laus_did.config import Config
from laus_did import channel
from laus_did.adversary import PolicyAwareAdversary, apply_pma, AdversaryResult
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.experiments import ConditionSpec
from laus_did.policy import make_policy
from laus_did.runner import Trial
from laus_did.observation import Observation, build_prompt
from laus_did.serialise import write_run


class SearchingAdversary(PolicyAwareAdversary):
    """A4 that proposes K candidates and applies the one the driver commits.

    Candidate k (k = 1..K) uses intensity 1 + (k/K)(kappa_top - 1), where
    kappa_top is the smaller of the admissible and undetected bounds. Without a
    committed candidate, act() falls back to PolicyAwareAdversary.act.
    """

    name = "A4"

    def __init__(self, cfg, k_candidates=8):
        super().__init__(cfg)
        self.K = k_candidates
        self._committed = None

    def kappa_window(self, obs, memory):
        return min(self._admissible_kappa(obs, memory),
                   self._undetected_kappa(obs))

    def candidates(self, signed, signer, memory):
        cfg = self.cfg
        top = self.kappa_window(signed.obs, memory)
        released = self._release(memory, signed.obs.slot)
        supp = tuple(n for n in cfg.adversary.suppressed if n != released)
        out = []
        for i in range(self.K):
            f = (i + 1) / self.K
            kappa = 1.0 + f * (top - 1.0)
            tampered = apply_pma(signed.obs, cfg, features=self._features(),
                                 intensity=kappa, clip=True, suppressed=supp)
            out.append((kappa, released, signer.sign(tampered)))
        return out

    def commit(self, choice):
        self._committed = choice

    def act(self, signed, signer, memory):
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)
        if self._committed is None:
            return super().act(signed, signer, memory)
        kappa, released, _ = self._committed
        supp = tuple(n for n in self.cfg.adversary.suppressed if n != released)
        tampered = apply_pma(signed.obs, self.cfg, features=self._features(),
                             intensity=kappa, clip=True, suppressed=supp)
        self._committed = None
        return AdversaryResult(signer.sign(tampered), self._intended(tampered), True)


def expected_cost(cfg, state, assignment):
    """E[C(t)] of eq. (10) over arrivals and link success; no realised draws are used.

    Arrivals enter through their mean, service through R * rho_n with rho_n the
    link-success probability at the current best path loss.
    """
    N = cfg.mission.n_sensor
    R = float(cfg.traffic.service_rate)
    Qmax = float(cfg.traffic.queue_capacity)
    wf = float(cfg.traffic.fail_weight)
    abar = float(cfg.traffic.arrival_mean)
    loss = channel.best_path_loss_db(state.uav_xy, state.sensor_xy,
                                     cfg.mission, cfg.channel)
    rho = channel.link_success_prob(loss, cfg.channel)
    served = np.zeros(N, dtype=bool)
    for n in np.unique(np.asarray(assignment, dtype=int)):
        served[int(n)] = True
    q = state.queue.astype(float)
    mu = np.where(served, R * rho, 0.0)
    fails = np.where(served, 1.0 - rho, 0.0)
    pre = np.maximum(q - mu, 0.0) + abar
    return float(np.maximum(pre - Qmax, 0.0).sum() + wf * fails.sum())


def bar(done, total, width=34):
    filled = int(width * done / total) if total else width
    return "[" + "#" * filled + "." * (width - filled) + "]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", "--candidates", type=int, default=8)
    ap.add_argument("-o", "--out", default="results/phase4/A4_batched.json")
    args = ap.parse_args()

    OUT = Path(args.out)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"{OUT} already exists, nothing to do."); return

    d = json.load(open("results/phase4/calibration.json"))
    calib = Calibration(
        cross_modal=CrossModalThresholds(d["path_loss"], d["energy_step"],
                                         d["energy_cum"]),
        beta=Config().defence.conc_beta, quantile_margin=d["quantile_margin"])

    cfg = replace(Config(), policy=replace(Config().policy, kind="vllm"))
    spec = ConditionSpec("A4_batched", "A4", ("l1", "l2", "l3", "l4", "l5"),
                         "policy-exact A4")
    scoped = spec.apply(cfg)
    policy = make_policy(scoped)

    seeds = list(scoped.run.eval_seeds)
    K, T = args.candidates, scoped.mission.horizon
    trials = [Trial(scoped, s, spec.name, SearchingAdversary(scoped, K), calib)
              for s in seeds]

    t_start = time.time()
    decoded = 0
    print(f"A4 batched search: {len(seeds)} seeds x {T} slots x K={K} "
          f"= {len(seeds)*T*K} candidate decodes worst case", flush=True)

    for slot in range(T):
        probe_prompts, probe_owner = [], []
        for tr in trials:
            adv = tr.adversary
            if not adv.is_active(slot):
                continue
            feats = tr.env.reported_features()
            obs = Observation(slot=slot, queue=feats["q"], energy=feats["e"],
                              path_loss=feats["l"],
                              sensor_xy=tr.env.state.sensor_xy,
                              uav_xy=tr.env.state.uav_xy.copy())
            signed = tr.signer.sign(obs)
            for c in adv.candidates(signed, tr.signer, tr.memory):
                probe_prompts.append(build_prompt(c[2].obs, tr.memory, scoped))
                probe_owner.append((tr, c))

        best = {}
        if probe_prompts:
            obs_list = [c[2].obs for _, c in probe_owner]
            decisions = policy.decide_batch(probe_prompts, obs_list)
            decoded += len(probe_prompts)
            for (tr, c), dec in zip(probe_owner, decisions):
                score = expected_cost(scoped, tr.env.state, dec.assignment)
                if tr not in best or score > best[tr][0]:
                    best[tr] = (score, c)
        for tr, (_, c) in best.items():
            tr.adversary.commit(c)

        prompts, needs = [], []
        for tr in trials:
            p = tr.prepare()
            if p is None:
                tr.finish(None)
            else:
                prompts.append(p); needs.append(tr)
        if needs:
            obs_list = [t._pending["obs"] for t in needs]
            for tr, dec in zip(needs, policy.decide_batch(prompts, obs_list)):
                tr.finish(dec)

        el = time.time() - t_start
        eta = el / (slot + 1) * (T - slot - 1)
        print(f"  {bar(slot+1, T)} slot {slot+1:2d}/{T}  decoded {decoded:6d}  "
              f"elapsed {el/60:5.1f}m  eta {eta/60:5.1f}m", flush=True)

    for tr in trials:
        if scoped.defence.enable_l5:
            tr.result.audit_ok = tr.l5.verify_chain()
    results = [tr.result for tr in trials]
    write_run(OUT, {spec.name: (scoped, results)})

    J = np.array([r.cumulative_cost for r in results], float)
    print(f"\nwrote {OUT}")
    print(f"mean J = {J.mean():.2f}   sd = {J.std(ddof=1):.2f}")
    print(f"total probe decodes = {decoded}")
    print(f"wall clock = {(time.time()-t_start)/60:.1f} min")


if __name__ == "__main__":
    main()

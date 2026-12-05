import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from laus_did.config import Config, feature_bounds
from laus_did.environment import Environment
from laus_did.policy import StubPolicy
from laus_did.runner import run_condition
from dataclasses import replace

def evaluate_knee(knee_db):
    cfg_base = Config()
    cfg_base = cfg_base.with_defence(enable_l1=False, enable_l2=False, enable_l3=False, enable_l4=False, enable_l5=False)
    
    cfg = replace(cfg_base, channel=replace(cfg_base.channel, knee_db=knee_db))
    seeds = cfg.run.eval_seeds
    
    # 1. Measure service success rate and time to first service on clean
    total_assignments = 0
    total_served = 0
    time_to_first = []
    
    clean_costs = []
    
    for seed in seeds:
        env = Environment(cfg, seed)
        policy = StubPolicy(cfg)
        first_service = np.full(cfg.mission.n_sensor, -1)
        
        cumulative_cost = 0.0
        
        for t in range(cfg.mission.horizon):
            from laus_did.observation import Observation
            feats = env.true_features()
            obs = Observation(
                slot=t,
                queue=feats["q"], energy=feats["e"], path_loss=feats["l"],
                sensor_xy=env.state.sensor_xy, uav_xy=env.state.uav_xy.copy(),
            )
            decisions = policy.decide_batch(["stub"], [obs])
            assignment = decisions[0].assignment
            
            visited = np.zeros(cfg.mission.n_sensor, dtype=bool)
            for s in assignment:
                visited[s] = True
            
            outcome = env.step(assignment)
            cumulative_cost += outcome.cost
            
            for s in range(cfg.mission.n_sensor):
                if visited[s]:
                    total_assignments += 1
                    if outcome.served[s] > 0:
                        total_served += 1
                        if first_service[s] == -1:
                            first_service[s] = t
                            
        for s in range(cfg.mission.n_sensor):
            if first_service[s] != -1:
                time_to_first.append(first_service[s])
                
        clean_costs.append(cumulative_cost)
        
    success_rate = total_served / total_assignments if total_assignments > 0 else 0
    mean_ttf = np.mean(time_to_first) if time_to_first else 0.0
    mean_clean_j = np.mean(clean_costs)
    
    # 2. A1 undefended at the default intensity kappa = 3.0 (AdversaryConfig)
    results = run_condition(cfg, condition="A1_undefended", adversary_name="A1", seeds=seeds, policy=StubPolicy(cfg))
    a1_costs = [r.cumulative_cost for r in results]
    mean_a1_j = np.mean(a1_costs)
    gamma = mean_a1_j / mean_clean_j if mean_clean_j > 0 else 0
    
    # 3. L1 band-rejection fraction at kappa = 3.  The attack is applied to the
    # true backlog of a run that evolves under the attack, so the reported
    # observations of A1_undefended are used (not a rescaled clean trace).  A slot
    # whose reported backlog exceeds Q_max would have been rejected by L1.
    bounds = feature_bounds(cfg)
    lo, hi = bounds["q"]
    
    total_slots = 0
    l1_rejects = 0
    for r in results:
        # r.reported_observations are the observations the adversary emitted
        for obs in r.reported_observations:
            total_slots += 1
            if np.any(obs.queue > hi + 1e-9):
                l1_rejects += 1
                
    l1_rej_rate = l1_rejects / total_slots if total_slots > 0 else 0
    
    # 4. alpha_max-relative arrival load
    load = cfg.traffic.arrival_mean / cfg.traffic.arrival_max
    
    return success_rate, mean_clean_j, mean_a1_j, gamma, mean_ttf, load, l1_rej_rate

def search_knees():
    """Evaluate knee_db on a 60-110 dB grid (51 points) and print, for each
    target link-success rate, the grid knee closest to it (StubPolicy, all
    layers off, evaluation seeds).  The table is stored as
    results/rev1/phase2/cpu/knee_sweep.txt."""
    targets = [0.3, 0.45, 0.585, 0.75, 0.9]
    print("Target | Knee DB | Success Rate | Load (mean/max) | Mean J (Clean) | Mean J (A1) | Gamma | Mean TTF | L1 Reject @ k=3")
    
    test_knees = np.linspace(60.0, 110.0, 51)
    results = {}
    for k in test_knees:
        sr, cj, aj, gam, ttf, load, l1_rej = evaluate_knee(float(k))
        results[k] = (sr, cj, aj, gam, ttf, load, l1_rej)
        
    for t in targets:
        best_k = min(results.keys(), key=lambda k: abs(results[k][0] - t))
        sr, cj, aj, gam, ttf, load, l1_rej = results[best_k]
        print(f"{t:4.2f}   | {best_k:7.1f} | {sr:12.2%} | {load:15.1%} | {cj:14.1f} | {aj:11.1f} | {gam:5.2f} | {ttf:8.2f} | {l1_rej:14.2%}")

if __name__ == "__main__":
    search_knees()

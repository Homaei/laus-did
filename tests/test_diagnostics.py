"""Decision diagnostics (index bias, queue percentile) and the promoted-share summary."""
import numpy as np
from laus_did.config import Config
from laus_did.policy import Policy, Decision
from laus_did.runner import run_condition
from laus_did.diagnostics import compute_diagnostics
from laus_did.experiments import build_report

class SyntheticPolicy(Policy):
    """Always assigns the three highest-index sensors N-1, N-2, N-3."""
    def decide_batch(self, prompts, observations) -> list[Decision]:
        decisions = []
        for obs in observations:
            n_sensor = len(obs.queue)
            # Always pick N-1, N-2, N-3 (assumes n_uav = 3)
            assignment = np.array([n_sensor - 1, n_sensor - 2, n_sensor - 3], dtype=np.int32)
            decisions.append(Decision(assignment=assignment, latency_ms=1.0, from_cache=False))
        return decisions

def test_synthetic_policy_diagnostics():
    """A policy pinned to the highest indices has index_bias > 0.9 and a queue percentile near 0.5."""
    import dataclasses
    cfg = Config()
    cfg = dataclasses.replace(cfg, mission=dataclasses.replace(cfg.mission, horizon=1))
    policy = SyntheticPolicy(cfg)
    
    # Run a clean condition with the synthetic policy
    results = run_condition(cfg, "clean", "clean", [0], policy=policy)
    
    diag = compute_diagnostics(results, cfg.mission.n_sensor, cfg.mission.n_uav)
    
    assert diag["index_bias"] is not None
    assert diag["index_bias"] > 0.9
    
    assert diag["queue_percentile"] is not None
    # The last three sensors hold queues unrelated to their index, so the
    # percentile of the chosen queues is near 0.5.
    assert 0.4 <= diag["queue_percentile"] <= 0.6
    

def test_stub_policy_queue_percentile():
    """The stub policy picks sensors with large queues: queue percentile > 0.9."""
    from laus_did.policy import make_policy
    cfg = Config()
    policy = make_policy(cfg) # default is stub
    
    # Run a clean condition with the stub policy
    results = run_condition(cfg, "clean", "clean", [0], policy=policy)
    
    diag = compute_diagnostics(results, cfg.mission.n_sensor, cfg.mission.n_uav)
    
    assert diag["queue_percentile"] is not None
    # The stub policy ranks sensors by the reported priority score, which is
    # strongly correlated with queue length.
    assert diag["queue_percentile"] > 0.9

def test_promoted_share():
    """summarise reports a promoted share of 0.25 for trials with 2/10 and 3/10 promoted picks."""
    from laus_did.metrics import summarise
    from laus_did.runner import TrialResult
    
    # Two synthetic TrialResults
    r1 = TrialResult(seed=0, condition="clean", cumulative_cost=0)
    r1.promoted_picks = 2
    r1.total_picks = 10
    
    r2 = TrialResult(seed=1, condition="clean", cumulative_cost=0)
    r2.promoted_picks = 3
    r2.total_picks = 10
    
    # promoted share as computed by summarise
    summary = summarise([r1, r2], "clean", None)
    assert summary.promoted_share == 0.25  # 5 / 20

import numpy as np
from typing import Sequence
from .runner import TrialResult
import re

def detect_degeneration(text: str) -> bool:
    """
    Return True if the text contains a line or a sentence repeated 5 or more
    times consecutively (degenerate model output).
    """
    # Check lines
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    consecutive = 1
    for j in range(1, len(lines)):
        if lines[j] == lines[j-1]:
            consecutive += 1
            if consecutive >= 5:
                return True
        else:
            consecutive = 1
            
    # Check sentences
    sentences = [s.strip() for s in re.split(r'[.!?]', text) if s.strip()]
    consecutive = 1
    for j in range(1, len(sentences)):
        if sentences[j] == sentences[j-1]:
            consecutive += 1
            if consecutive >= 5:
                return True
        else:
            consecutive = 1
            
    return False


def compute_diagnostics(results: Sequence[TrialResult], n_sensor: int, n_uav: int) -> dict:
    """
    Policy diagnostics over all slots where the model decided (non-fallback).

    Returns index_bias (mean chosen sensor id / (N - 1); 0.5 for an unbiased
    policy), queue_percentile (mean normalised rank of the reported queue of
    the chosen sensors, in [0, 1]) and feature_overlap (per feature, the share
    of picks that fall in the top-U sensors of a single-feature ranking).
    All values are None if no slot was decided; empty results give {}.
    """
    if not results:
        return {}

    total_picks = 0
    sum_index_bias = 0.0
    sum_queue_percentile = 0.0
    
    total_slots = 0
    overlap_q = 0
    overlap_e = 0
    overlap_l = 0

    for r in results:
        # Paired per-slot inputs from TrialResult, non-fallback slots only:
        # r.proposed_assignments: list[np.ndarray]
        # r.reported_observations: list[Observation]
        
        for proposed, obs in zip(r.proposed_assignments, r.reported_observations):
            total_slots += 1
            total_picks += len(proposed)
            
            # 1. index_bias: mean of (chosen sensor id / (N-1))
            sum_index_bias += np.sum(proposed / (n_sensor - 1))
            
            # 2. queue_percentile: rank of the REPORTED queue.
            # Using rankdata to handle ties (average rank).
            import scipy.stats
            # rankdata gives ranks starting at 1. We subtract 1 to start at 0.
            q_ranks = (scipy.stats.rankdata(obs.queue) - 1.0) / (n_sensor - 1)
            sum_queue_percentile += np.sum(q_ranks[proposed])
            
            # 3. feature_overlap: top-U overlap against three single-feature reference rankings
            proposed_set = set(int(a) for a in proposed)
            
            # Queue descending
            top_q = set(np.argsort(-obs.queue, kind="stable")[:n_uav].tolist())
            overlap_q += len(proposed_set & top_q)
            
            # Energy ascending
            # Ascending energy (low energy = urgent) follows the assumed sign
            # direction["e"] = -1 in AdversaryConfig (config.py).
            top_e = set(np.argsort(obs.energy, kind="stable")[:n_uav].tolist())
            overlap_e += len(proposed_set & top_e)
            
            # Path loss ascending
            top_l = set(np.argsort(obs.path_loss, kind="stable")[:n_uav].tolist())
            overlap_l += len(proposed_set & top_l)

    if total_picks == 0:
        return {
            "index_bias": None,
            "queue_percentile": None,
            "feature_overlap": None
        }

    return {
        "index_bias": float(sum_index_bias / total_picks),
        "queue_percentile": float(sum_queue_percentile / total_picks),
        "feature_overlap": {
            "q": float(overlap_q / (total_slots * n_uav)),
            "e": float(overlap_e / (total_slots * n_uav)),
            "l": float(overlap_l / (total_slots * n_uav)),
        }
    }

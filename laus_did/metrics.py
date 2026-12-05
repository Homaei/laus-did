"""
Metrics and statistics, Sec III-F, equations (27) to (29).

Everything here consumes TrialResult objects and produces numbers that go
straight into the tables.  The paired structure matters: for a given seed every
condition saw the same environment stream, so a paired test is the right one and
an unpaired test would throw away most of the power.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Sequence

import numpy as np

from .runner import TrialResult


@dataclass
class ConditionSummary:
    """One row of the results table."""

    condition: str
    n: int
    mean_cost: float
    std_cost: float
    median_cost: float
    ci_low: float
    ci_high: float
    degradation_ratio: float | None = None
    attack_success_rate: float | None = None
    fallback_fraction: float = 0.0
    mean_inference_ms: float = 0.0
    mean_defence_ms: float = 0.0
    defence_overhead_pct: float = 0.0
    follow_rate: float | None = None
    promoted_share: float | None = None
    n_decided: int = 0
    index_bias: float | None = None
    queue_percentile: float | None = None
    feature_overlap: dict | None = None
    audit_intact: bool = True
    budget_hit_fraction: float | None = 0.0
    degenerate_fraction: float | None = 0.0
    # ordered ASR, attacked-slot count and per-run L5 / rejection counters
    attack_success_rate_ordered: float | None = None
    attacked_slots: int = 0
    r_total: int = 0
    short_trips: int = 0
    long_trips: int = 0
    fallback_activations: int = 0
    qcheck_stale_slots: int = 0
    rejections_by_reason: dict | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _bootstrap_ci(values: np.ndarray, alpha: float = 0.05, n_boot: int = 10_000,
                  seed: int = 12345) -> tuple[float, float]:
    """
    Percentile bootstrap interval for the mean.

    Bootstrap rather than a normal interval because with N=30 we have no reason
    to assume the cost distribution is symmetric, and under attack it very
    clearly is not.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return lo, hi


def attack_success_rate(results: Sequence[TrialResult]) -> float | None:
    """
    Fraction of slots in which the adversary's intended assignment was actuated,
    eq. (28).

    This separates a defence that takes control away from the adversary from one
    that merely absorbs the cost.  Two defences can share a degradation ratio and
    differ completely here.
    """
    hits = total = 0
    for r in results:
        for actuated, intended in zip(r.assignments, r.intended):
            if intended is None:
                continue
            total += 1
            if np.array_equal(np.sort(actuated), np.sort(intended)):
                hits += 1
    return hits / total if total else None


def attack_success_rate_ordered(results: Sequence[TrialResult]) -> float | None:
    """Ordered attack success rate (secondary metric): a slot counts only if
    every UAV u is sent to the adversary's intended sensor for u."""
    hits = total = 0
    for r in results:
        for actuated, intended in zip(r.assignments, r.intended):
            if intended is None:
                continue
            total += 1
            hits += bool(np.array_equal(np.asarray(actuated), np.asarray(intended)))
    return hits / total if total else None


def chance_levels(n_uav: int, n_sensor: int) -> dict:
    """ASR of a scheduler drawing each UAV's sensor uniformly at random:
    order-insensitive (distinct target set) U!/N^U, ordered N^-U."""
    import math
    return {"order_insensitive": math.factorial(n_uav) / n_sensor ** n_uav,
            "ordered": float(n_sensor) ** (-n_uav)}


def attacked_slots(results: Sequence[TrialResult]) -> int:
    return sum(bool(a) for r in results for a in r.adversary_active)


def layer_tpr(results: Sequence[TrialResult], layer: str, adversary_caused: bool = False) -> float:
    """Fraction of attacked slots in which `layer` rejected (denominator =
    attacked slots).  adversary_caused counts only rejections whose cause label
    is "adversary" (fresh evidence, not a stale anchor)."""
    hits = total = 0
    for r in results:
        for rep, active, cause in zip(r.reports, r.adversary_active, r.causes):
            if not active:
                continue
            total += 1
            v = getattr(rep, layer)
            if v.reason == "disabled" or v.passed:
                continue
            key = "l3a" if layer == "l3a" else layer
            hits += (cause.get(key) == "adversary") if adversary_caused else 1
    return hits / total if total else float("nan")


def run_counters(r: TrialResult) -> dict:
    """Per-run rejection, kill-switch and stale-anchor counters."""
    from collections import Counter
    reasons = Counter()
    for rep in r.reports:
        for name in ("l1", "l2", "l3a", "l3b"):
            v = getattr(rep, name)
            if not v.passed and v.reason != "disabled":
                reasons[f"{name}:{v.reason}"] += 1
    return {"r_total": int(sum(r.r_flags)), "short_trips": r.short_trips,
            "long_trips": r.long_trips, "fallback_activations": r.fallback_activations,
            "fallback_slots": int(r.fallback_slots),
            "qcheck_stale_slots": int(r.qcheck_stale_slots),
            "rejections_by_reason": dict(reasons)}


def summarise(
    results: Sequence[TrialResult],
    condition: str,
    clean_mean: float | None = None,
) -> ConditionSummary:
    """Collapse a set of seeds into one table row."""
    costs = np.array([r.cumulative_cost for r in results], dtype=float)
    lo, hi = _bootstrap_ci(costs)

    inf_ms = np.array([np.mean(r.inference_latency_ms) for r in results])
    def_ms = np.array([np.mean(r.defence_latency_ms) for r in results])
    inf_mean = float(np.mean(inf_ms)) if inf_ms.size else 0.0
    def_mean = float(np.mean(def_ms)) if def_ms.size else 0.0

    slots = sum(len(r.per_slot_cost) for r in results) or 1
    fallback = sum(r.fallback_slots for r in results) / slots

    from .diagnostics import compute_diagnostics
    n_uav = len(results[0].assignments[0]) if results and results[0].assignments else 3
    n_sensor = len(results[0].reported_observations[0].queue) if results and results[0].reported_observations else 20
    diag = compute_diagnostics(results, n_sensor, n_uav)
    from collections import Counter
    counters = [run_counters(r) for r in results]
    reasons = Counter()
    for c in counters:
        reasons.update(c["rejections_by_reason"])

    return ConditionSummary(
        attack_success_rate_ordered=attack_success_rate_ordered(results),
        attacked_slots=attacked_slots(results),
        r_total=sum(c["r_total"] for c in counters),
        short_trips=sum(c["short_trips"] for c in counters),
        long_trips=sum(c["long_trips"] for c in counters),
        fallback_activations=sum(c["fallback_activations"] for c in counters),
        qcheck_stale_slots=sum(c["qcheck_stale_slots"] for c in counters),
        rejections_by_reason=dict(reasons),
        condition=condition,
        n=len(results),
        mean_cost=float(costs.mean()),
        std_cost=float(costs.std(ddof=1)) if len(costs) > 1 else 0.0,
        median_cost=float(np.median(costs)),
        ci_low=lo,
        ci_high=hi,
        degradation_ratio=(float(costs.mean() / clean_mean) if clean_mean else None),
        attack_success_rate=attack_success_rate(results),
        fallback_fraction=fallback,
        mean_inference_ms=inf_mean,
        mean_defence_ms=def_mean,
        defence_overhead_pct=(100.0 * def_mean / inf_mean) if inf_mean > 0 else float("nan"),
        follow_rate=(
            sum(r.follow_overlap for r in results) / (sum(r.follow_slots for r in results) * len(results[0].assignments[0]))
            if sum(r.follow_slots for r in results) else None
        ),
        promoted_share=(
            sum(r.promoted_picks for r in results) / sum(r.total_picks for r in results)
            if sum(r.total_picks for r in results) else None
        ),
        n_decided=sum(len(r.proposed_assignments) for r in results),
        index_bias=diag.get("index_bias"),
        queue_percentile=diag.get("queue_percentile"),
        feature_overlap=diag.get("feature_overlap"),
        audit_intact=all(r.audit_ok for r in results),
        budget_hit_fraction=(
            sum(r.budget_hit_slots for r in results) / sum(r.measured_fidelity_slots for r in results)
            if sum(r.measured_fidelity_slots for r in results) else None
        ),
        degenerate_fraction=(
            sum(r.degenerate_slots for r in results) / sum(r.measured_fidelity_slots for r in results)
            if sum(r.measured_fidelity_slots for r in results) else None
        ),
    )


# ---------------------------------------------------------------------------
# Per layer detection accounting
# ---------------------------------------------------------------------------
def layer_rates(
    attacked: Sequence[TrialResult],
    clean: Sequence[TrialResult],
) -> dict[str, dict[str, float]]:
    """
    True positive rate per layer on attacked slots, false positive rate on clean
    slots.

    Both are measured at the same calibration point, eq. (26), so the false
    positive column can be read against the design target rather than as
    something discovered after the fact.
    """
    def fired(results: Sequence[TrialResult], layer: str) -> float:
        hits = total = 0
        for r in results:
            for rep in r.reports:
                verdict = getattr(rep, layer)
                if verdict.reason == "disabled":
                    continue
                total += 1
                if not verdict.passed:
                    hits += 1
        return hits / total if total else float("nan")

    out: dict[str, dict[str, float]] = {}
    for layer in ("l1", "l2", "l3a", "l3b"):
        out[layer] = {"tpr": fired(attacked, layer), "fpr": fired(clean, layer)}
    return out


def defence_tax(clean_defended: Sequence[TrialResult],
                clean_undefended: Sequence[TrialResult]) -> float:
    """
    What the stack costs when nobody is attacking, eq. (29).

    Reported next to the false positive rate so the price of the architecture
    stays visible independently of its protective effect.
    """
    a = np.mean([r.cumulative_cost for r in clean_defended])
    b = np.mean([r.cumulative_cost for r in clean_undefended])
    return float(a - b)


# ---------------------------------------------------------------------------
# Significance
# ---------------------------------------------------------------------------
def paired_wilcoxon(a: Sequence[TrialResult], b: Sequence[TrialResult]) -> dict:
    """
    Wilcoxon signed rank over seeds.

    Requires the two conditions to cover the same seeds in the same order, which
    the runner guarantees, and which is only meaningful because the environment
    stream is action independent (see the note at the top of environment.py).
    """
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return {"error": "scipy not installed"}

    sa = [r.seed for r in a]
    sb = [r.seed for r in b]
    if sa != sb:
        raise ValueError(f"conditions are not paired: {sa} vs {sb}")

    x = np.array([r.cumulative_cost for r in a], dtype=float)
    y = np.array([r.cumulative_cost for r in b], dtype=float)
    if np.allclose(x, y):
        return {"statistic": 0.0, "p_value": 1.0, "note": "identical"}
    stat, p = wilcoxon(x, y)
    return {"statistic": float(stat), "p_value": float(p)}


def friedman(all_conditions: dict[str, Sequence[TrialResult]]) -> dict:
    """Friedman test across every condition at once, over the shared seeds."""
    try:
        from scipy.stats import friedmanchisquare
    except ImportError:
        return {"error": "scipy not installed"}

    names = list(all_conditions)
    if len(names) < 3:
        return {"error": "friedman needs at least three conditions"}
    seeds = [r.seed for r in all_conditions[names[0]]]
    columns = []
    for name in names:
        rs = all_conditions[name]
        if [r.seed for r in rs] != seeds:
            raise ValueError(f"condition {name} is not paired with {names[0]}")
        columns.append([r.cumulative_cost for r in rs])
    stat, p = friedmanchisquare(*columns)
    return {"statistic": float(stat), "p_value": float(p), "conditions": names}

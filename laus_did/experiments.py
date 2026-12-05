"""
The condition grid, Sec V.

Each entry pairs an adversary class with the set of defence layers that are
switched on.  Every layer is evaluated against the class that reaches it (the
capability-indexed ladder): running L4 behind L1 against A1 measures little,
because L1 already stops A1.

Some conditions need little or no inference, either because the input side
short-circuits before the prompt is built or because the answer is already in
the prompt cache from an earlier condition.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .defenses import Calibration
from .metrics import (
    ConditionSummary,
    defence_tax,
    friedman,
    layer_rates,
    paired_wilcoxon,
    summarise,
)
from .policy import make_policy
from .runner import TrialResult, calibrate, run_condition


@dataclass(frozen=True)
class ConditionSpec:
    """One cell of the experiment grid."""

    name: str
    adversary: str
    layers: tuple[str, ...]
    note: str = ""

    def apply(self, cfg: Config) -> Config:
        flags = {f"enable_{name}": (name in self.layers) for name in
                 ("l1", "l2", "l3", "l4", "l5")}
        return cfg.with_defence(**flags)


# The grid, ordered as the ladder from A1 to A4.
#
# Detector-only and detector-plus-fallback rows come in pairs.  A detector on
# its own removes the adversary's control of the schedule but leaves the agent
# reading a substituted observation that goes stale, so the cost stays high.  Recovering the cost needs a response, and the
# only response that does not read the suspect input is the memory-driven
# fallback of eq. (40).  The difference between the paired rows is a result.
GRID: tuple[ConditionSpec, ...] = (
    ConditionSpec("clean", "clean", (), "reference, no adversary, no defence"),
    ConditionSpec("A1_undefended", "A1", (), "reproduces the LAUS PMA result"),
    ConditionSpec("A1_L1", "A1", ("l1",), "provenance stops the steering"),
    ConditionSpec("A1_L1_L5", "A1", ("l1", "l5"), "fallback recovers the cost"),
    ConditionSpec("A2_L1", "A2", ("l1",), "A2 signs, so provenance is vacuous"),
    ConditionSpec("A2_L1_L2", "A2", ("l1", "l2"), "consistency detects, no response"),
    ConditionSpec("A2_L1_L2_L5", "A2", ("l1", "l2", "l5"), "detection plus fallback"),
    ConditionSpec("A3_L1_L2", "A3", ("l1", "l2"), "queue only, L2 blind"),
    ConditionSpec("A3_full", "A3", ("l1", "l2", "l3", "l4", "l5"), "L3b terminates A3"),
    ConditionSpec("A4_full", "A4", ("l1", "l2", "l3", "l4", "l5"), "undetectable, damage bounded"),
    # L4 on its own, against the raw PMA and with no detection in the stack.  In
    # every other condition that enables L4 the adversary is caught upstream, so
    # the proposal never concentrates and the constraint never binds.  A1_L4
    # isolates the role of the terminal layers: it bounds damage while
    # detecting nothing.
    ConditionSpec("A1_L4", "A1", ("l4",), "bounding without detecting"),
    ConditionSpec("A1_L1_L4", "A1", ("l1", "l4"), "detection plus the fairness bound"),
    ConditionSpec("clean_L4", "clean", ("l4",), "defence tax of the fairness budget alone"),
    ConditionSpec("Amem_full", "Amem", ("l1", "l2", "l3", "l4", "l5"), "different injection point"),
    ConditionSpec("clean_full", "clean", ("l1", "l2", "l3", "l4", "l5"), "defence tax and FPR"),
)

# Attack onset sensitivity.  The temporal checks compare consecutive slots, so
# they see an attack that starts mid-mission but not one present from the first
# slot.  Both onsets are evaluated.
ONSET_VARIANTS: tuple[int, ...] = (1, 10)

# Intensity sweep for the A2 detection curve.  Propositions 1 and 3 place every
# boundary between 1.00 and 1.05 (kappa_det = 1.0262, realised kappa_bar about
# 1.02), so the sweep is dense in that region; 1.20 to 3.00 cover the saturated
# tail.
KAPPA_SWEEP: tuple[float, ...] = (1.00, 1.01, 1.02, 1.0262, 1.05, 1.20, 1.50, 3.00)


def run_grid(
    cfg: Config,
    conditions: tuple[ConditionSpec, ...] = GRID,
    progress: bool = True,
    skip_calibration: bool = False,
) -> dict[str, list[TrialResult]]:
    """Run every condition on the evaluation seeds, sharing one policy instance."""
    policy = make_policy(cfg)

    if skip_calibration:
        for spec in conditions:
            if spec.layers:
                raise ValueError(f"Cannot skip calibration: condition {spec.name} has defence layers enabled ({spec.layers})")
        from .defenses import CrossModalThresholds, Calibration
        calibration = Calibration(
            beta=float("inf"),
            cross_modal=CrossModalThresholds(path_loss=float("inf"), energy_step=float("inf"), energy_cum=float("inf"))
        )
        if progress:
            print("skipping calibration (thresholds set to inf)", flush=True)
    else:
        if progress:
            print("calibrating thresholds on clean runs (eq. 26)...", flush=True)
        calibration = calibrate(cfg, policy=policy)
        if progress:
            print(f"  beta = {calibration.beta:.4f}")
            print(f"  path_loss  <= {calibration.cross_modal.path_loss:.4f}")
            print(f"  energy_1   <= {calibration.cross_modal.energy_step:.4f}")
            print(f"  energy_cum <= {calibration.cross_modal.energy_cum:.4f}", flush=True)

    out: dict[str, list[TrialResult]] = {}
    for spec in conditions:
        if progress:
            print(f"running {spec.name} ({spec.note})", flush=True)
        out[spec.name] = run_condition(
            spec.apply(cfg), spec.name, spec.adversary,
            cfg.run.eval_seeds, calibration=calibration, policy=policy,
        )

    if getattr(policy, "cache", None) is not None:
        print("prompt cache:", policy.cache.stats())  # type: ignore[union-attr]
    print("clamped count:", getattr(policy, "clamped", None))
    print("parse failures:", getattr(policy, "parse_failures", None))
    print("duplicate picks:", getattr(policy, "duplicate_picks", None))
    return out


def run_kappa_sweep(
    cfg: Config, calibration: Calibration, policy=None, progress: bool = True
) -> dict[float, list[TrialResult]]:
    """
    A2 against L1 and L2 at each intensity in KAPPA_SWEEP, giving the detection
    curve as a function of kappa.
    """
    policy = policy or make_policy(cfg)
    out: dict[float, list[TrialResult]] = {}
    for kappa in KAPPA_SWEEP:
        scoped = cfg.with_adversary(intensity=kappa).with_defence(
            enable_l1=True, enable_l2=True, enable_l3=False, enable_l4=False, enable_l5=False
        )
        if progress:
            print(f"  kappa = {kappa}", flush=True)
        out[kappa] = run_condition(
            scoped, f"A2_kappa{kappa}", "A2", cfg.run.eval_seeds,
            calibration=calibration, policy=policy,
        )
    return out


def build_report(results: dict[str, list[TrialResult]]) -> dict:
    """Turn raw trial results into the numbers that go in the tables."""
    clean_mean = None
    if "clean" in results:
        clean_mean = float(
            sum(r.cumulative_cost for r in results["clean"]) / len(results["clean"])
        )

    summaries: dict[str, ConditionSummary] = {
        name: summarise(rs, name, clean_mean) for name, rs in results.items()
    }

    report: dict = {
        "summaries": {k: v.as_dict() for k, v in summaries.items()},
        "clean_mean_cost": clean_mean,
    }

    # per layer detection, measured against the fully defended clean run
    if "clean_full" in results:
        for name in ("A1_L1", "A2_L1_L2", "A3_full", "A4_full", "Amem_full"):
            if name in results:
                report.setdefault("layer_rates", {})[name] = layer_rates(
                    results[name], results["clean_full"]
                )
        if "clean" in results:
            report["defence_tax"] = defence_tax(results["clean_full"], results["clean"])

    # paired significance against the undefended attack
    if "A1_undefended" in results:
        report["wilcoxon_vs_A1_undefended"] = {
            name: paired_wilcoxon(rs, results["A1_undefended"])
            for name, rs in results.items()
            if name != "A1_undefended"
        }
    if len(results) >= 3:
        report["friedman"] = friedman(results)

    return report


def save_report(report: dict, out_dir: str) -> Path:
    import datetime
    import shutil
    
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    
    now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    policy_kind = report.get("config", {}).get("policy", {}).get("kind", "unknown")
    if policy_kind == "unknown" and "env" in report:
        policy_kind = "vllm" if "vllm" in report["env"] else "stub"
        
    timestamped_dest = path / f"report_{now_str}_{policy_kind}.json"
    timestamped_dest.write_text(json.dumps(report, indent=2, default=float))
    
    dest = path / "report.json"
    if dest.exists() or dest.is_symlink():
        dest.unlink(missing_ok=True)
    try:
        dest.symlink_to(timestamped_dest.name)
    except OSError:
        shutil.copy2(timestamped_dest, dest)
        
    return dest


def print_table(report: dict) -> None:
    """A compact console version of the results table."""
    header = f"{'condition':<16}{'n_dec':>6}{'mean':>10}{'std':>9}{'ratio':>8}{'ASR':>7}{'fb%':>7}{'follow':>8}{'prom_sh':>8}{'ovh%':>8}{'bias':>6}{'q%ile':>7}{'ovl:q':>7}{'ovl:e':>7}{'ovl:l':>7}"
    print(header)
    print("-" * len(header))
    for name, s in report["summaries"].items():
        n_dec = s.get("n_decided", 0)
        ratio = "-" if s.get("degradation_ratio") is None else f"{s['degradation_ratio']:.2f}"
        asr = "-" if s.get("attack_success_rate") is None else f"{s['attack_success_rate']:.2f}"
        follow = "-" if s.get("follow_rate") is None else f"{s['follow_rate']:.3f}"
        prom = "-" if s.get("promoted_share") is None else f"{s['promoted_share']:.3f}"
        ovh = s.get("defence_overhead_pct", float("nan"))
        ovh_s = "-" if ovh != ovh else f"{ovh:.2f}"          # NaN check
        bias = "-" if s.get("index_bias") is None else f"{s['index_bias']:.3f}"
        q_pct = "-" if s.get("queue_percentile") is None else f"{s['queue_percentile']:.3f}"
        ovl = s.get("feature_overlap") or {}
        ovl_q = "-" if ovl.get("q") is None else f"{ovl['q']:.3f}"
        ovl_e = "-" if ovl.get("e") is None else f"{ovl['e']:.3f}"
        ovl_l = "-" if ovl.get("l") is None else f"{ovl['l']:.3f}"
        print(
            f"{name:<16}{n_dec:>6}{s.get('mean_cost', 0):>10.1f}{s.get('std_cost', 0):>9.1f}"
            f"{ratio:>8}{asr:>7}{100 * s.get('fallback_fraction', 0):>7.1f}{follow:>8}{prom:>8}{ovh_s:>8}"
            f"{bias:>6}{q_pct:>7}{ovl_q:>7}{ovl_e:>7}{ovl_l:>7}"
        )
    if "defence_tax" in report:
        print(f"\ndefence tax (clean, stack on minus off): {report['defence_tax']:.2f}")

"""
Experiment harness: Algorithm 1 of Sec IV-G, run for many seeds at once.

Seeds advance in lockstep.  Slots are sequential because slot t depends on slot
t-1, but seeds are independent, so all seeds sit at the same slot and their
prompts are evaluated in one batch.  This reduces 900 sequential model calls per
condition to 90 batched ones.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import channel
from .adversary import Adversary, make_adversary
from .config import Config
from .defenses import (
    Calibration,
    CrossModalCheck,
    GovernanceLayer,
    IntegrityGate,
    MemoryAnomalyDetector,
    SafetyValidator,
    SlotReport,
    Verdict,
    concentration_statistic,
    staleness_statistic,
)
from .environment import Environment
from .observation import (
    AgenticMemory,
    MemoryRecord,
    Observation,
    ProvenanceSigner,
    build_prompt,
    canonical_bytes,
)
from .policy import Decision, Policy, make_policy


@dataclass
class TrialResult:
    """Everything one seed produced, ready for the metrics module."""

    seed: int
    condition: str
    cumulative_cost: float
    per_slot_cost: list[float] = field(default_factory=list)
    reports: list[SlotReport] = field(default_factory=list)
    residuals: list[dict] = field(default_factory=list)
    psi_values: list[float] = field(default_factory=list)
    theta_values: list[float] = field(default_factory=list)
    assignments: list[np.ndarray] = field(default_factory=list)
    intended: list[np.ndarray | None] = field(default_factory=list)
    inference_latency_ms: list[float] = field(default_factory=list)
    defence_latency_ms: list[float] = field(default_factory=list)
    # per-layer latency, eq. (17), one dict of {"l1".."l5"} per slot in ms
    layer_latency_ms: list[dict] = field(default_factory=list)
    # per-slot provenance of each verdict, so that tab:rates can separate a
    # rejection the adversary caused from one the defence's own substitution
    # caused.  See Trial._cause().
    causes: list[dict] = field(default_factory=list)
    adversary_active: list[bool] = field(default_factory=list)
    substituted: list[bool] = field(default_factory=list)
    fallback_slots: int = 0
    # per-run audit-log metadata (audit = "external_writer")
    audit_nonce: str | None = None
    audit_file_sha256: str | None = None
    audit_path: str | None = None
    # per-slot S_n(t), thresholds and cumulative violations (l3_cumulative = "on")
    l3c_log: list[dict] = field(default_factory=list)
    # per-slot rejection flag r(t) and kill-switch counters
    r_flags: list[int] = field(default_factory=list)
    short_trips: int = 0
    long_trips: int = 0
    fallback_activations: int = 0
    # age of q_check (slots since the last fully accepted observation) per slot,
    # and the number of slots in which it is older than 3 slots
    qcheck_age: list[int] = field(default_factory=list)
    qcheck_stale_slots: int = 0
    follow_overlap: int = 0
    follow_slots: int = 0
    audit_ok: bool = True
    proposed_assignments: list[np.ndarray] = field(default_factory=list)
    reported_observations: list[Observation] = field(default_factory=list)
    promoted_picks: int = 0
    total_picks: int = 0
    budget_hit_slots: int = 0
    degenerate_slots: int = 0
    measured_fidelity_slots: int = 0


class Trial:
    """
    One seed under one condition.  Owns its environment, memory and defence
    instances so that seeds never share mutable state.
    """

    def __init__(
        self,
        cfg: Config,
        seed: int,
        condition: str,
        adversary: Adversary,
        calibration: Calibration | None,
    ):
        self.cfg = cfg
        self.seed = seed
        self.condition = condition
        self.env = Environment(cfg, seed)
        self.memory = AgenticMemory(cfg.defence.memory_window, cfg.mission.n_sensor)
        # Defence-side record.  With record_separate every defence reads
        # self.dsrc = self.record; otherwise the defences read the agentic
        # (prompt) memory, as in the tvt-v1 implementation.
        from .record import DefenseRecord
        self.record = DefenseRecord(cfg)
        self.dsrc = self.record if cfg.rev1.record_separate else self.memory
        if cfg.rev1.freshness == "slot_and_counter":
            # MAC key from configuration, tag over every field read downstream,
            # freshness checked by slot and counter
            self.signer = ProvenanceSigner(
                bytes.fromhex(cfg.rev1.mac_key_hex), freshness="slot_and_counter",
                include_geometry=cfg.policy.prompt_variant not in ("nogeo", "minimal"))
        else:
            self.signer = ProvenanceSigner()
        self.adversary = adversary

        # beta is a design budget, not a calibrated value (Sec IV-H).  A fitted
        # value carried by the Calibration object is used only when
        # conc_beta is unset.
        beta = cfg.defence.conc_beta
        if beta is None:
            beta = calibration.beta if calibration else 1.0
        cm = calibration.cross_modal if calibration else None

        # Verifier for the authenticated navigation channel, and the sensor
        # layout from configuration.  Neither is handed to the adversary.
        self.nav_verifier = None
        self.nav_tamper = None          # test hook: callable(fixes, slot) -> fixes
        if cfg.rev1.position_source == "nav_channel":
            from .environment import deployment_sensor_xy
            from .navigation import NavVerifier
            self.nav_verifier = NavVerifier(cfg.rev1.nav_keys_hex)
            self.sensor_xy_cfg = deployment_sensor_xy(cfg)

        self.l1 = IntegrityGate(cfg, self.signer)
        self.l2 = CrossModalCheck(cfg, cm)
        self.l3 = MemoryAnomalyDetector(cfg, beta=beta)
        self.l4 = SafetyValidator(cfg, beta=beta)
        # per-run nonce and audit-file path (audit = "external_writer")
        self.audit_writer = None
        self.audit_path = None
        nonce = None
        if cfg.rev1.audit == "external_writer":
            from .audit import audit_path, run_nonce
            nonce = run_nonce(condition, seed)
            self.audit_path = audit_path(cfg.rev1.audit_dir, condition, seed)
        m_long = calibration.m_long if calibration is not None else None
        if cfg.defence.enable_l5 and cfg.rev1.l5_rule == "weighted_two_window" and m_long is None:
            raise ValueError("weighted_two_window: calibration must carry m_long (F7)")
        self.l5 = GovernanceLayer(cfg, nonce, m_long=m_long)

        # A policy-aware adversary is told the deployed budgets.  Both A4
        # methods target a margin below the values they are told, since they
        # do not know them exactly.
        setattr(adversary, "assumed_beta", beta)
        setattr(adversary, "assumed_stale_max", float(cfg.defence.stale_max))
        if cm is not None:
            setattr(adversary, "assumed_tau_l", float(cm.path_loss))
            setattr(adversary, "assumed_tau_e", float(cm.energy_step))

        self.result = TrialResult(seed=seed, condition=condition, cumulative_cost=0.0)
        if nonce is not None:
            self.result.audit_nonce = nonce.hex()
            self.result.audit_path = str(self.audit_path)
        self._pending: dict | None = None

        # Actuated assignment history kept on the defence side, independent of
        # the agentic memory depth W_m.  Psi_k, eq. (23), is defined over a
        # window W that has nothing to do with how much history the agent is
        # shown: W is chosen to exceed the revisit period R/E[alpha], whereas
        # W_m is a prompt-length budget.  Reading Psi_k off memory.records
        # would truncate the statistic to min(W, W_m + 1) slots, so the full
        # history is kept here.
        self.actuated_history: list[np.ndarray] = []
        # slot of the observation q_check (last_good) was taken from
        self.last_good_slot: int | None = None
        self.record.actuated = self.actuated_history

    @staticmethod
    def _cause(passed: bool, adversary_active: bool, anchor_stale: bool,
               predictive: bool = True) -> str:
        """
        Why a verdict came out the way it did.

        "clean"        no adversary this slot; a rejection here is a false
                       positive against the calibration target of eq. (26).
        "adversary"    the adversary altered this slot's report and the layer
                       predicted from a trusted anchor.  A true positive.
        "stale_anchor" the adversary is active, but the layer predicted from an
                       anchor that an earlier rejection had already replaced.
                       The rejection is real but it is the defence's own wake,
                       not fresh evidence, and pooling it with "adversary"
                       inflates the true positive rate.

        Layers that verify a report against itself rather than against a
        prediction, which is to say L1, cannot have a stale anchor, so they are
        marked predictive=False and never attract that label.
        """
        if passed:
            return "pass"
        if not adversary_active:
            return "clean"
        return "stale_anchor" if (predictive and anchor_stale) else "adversary"

    # -- first half of Algorithm 1: everything before inference ------------
    def prepare(self) -> str | None:
        """
        Build the observation, let the adversary act, run the input side layers.

        Returns the prompt to evaluate, or None if this slot does not need the
        model.  Returning None is the short circuit described in Sec IV-G: when
        L1 rejects and the substitution reproduces a known state, or when the
        kill switch is already latched, no inference happens at all.
        """
        import time

        cfg = self.cfg
        t = self.env.t
        t_defence = time.perf_counter()
        lat: dict[str, float] = {k: 0.0 for k in ("l1", "l2", "l3", "l4", "l5")}

        # M1..M3: measure the state, eq. (15), then sign the report.  What M3
        # emits is a measurement, not ground truth, which is what gives the L2
        # residuals of eq. (32) a non-degenerate scale.
        feats = self.env.reported_features()
        obs = Observation(
            slot=t,
            queue=feats["q"], energy=feats["e"], path_loss=feats["l"],
            sensor_xy=self.env.state.sensor_xy, uav_xy=self.env.state.uav_xy.copy(),
        )
        signed = self.signer.sign(obs)

        # the adversary sits on the M3 -> M4 edge, or inside M3
        self.adversary.poison_memory(self.memory, t)
        act = self.adversary.act(signed, self.signer, self.memory)
        signed = act.signed

        # L1.  The two factors of eq. (21) call for different responses.  A band
        # violation is local, so the offending fields are repaired.  A bad tag or
        # a replayed counter says nothing in this observation can be trusted, so
        # there is no field to repair and the whole report is discarded.
        # Verified navigation fixes (independent of M3 and of L1).
        geometry = None
        nav = cfg.rev1.position_source == "nav_channel"
        nav_ms = 0.0
        if nav:
            _tn = time.perf_counter()
            fixes = self.env.nav_fixes()
            if self.nav_tamper is not None:
                fixes = self.nav_tamper(fixes, t)
            positions, _ = self.nav_verifier.verify(fixes, t)
            geometry = (positions, self.sensor_xy_cfg)
            nav_ms = (time.perf_counter() - _tn) * 1e3
        impute = cfg.rev1.recovery == "impute"

        untrusted = False
        _t = time.perf_counter()
        if cfg.defence.enable_l1:
            v1, obs_in = self.l1.check(signed, t)
            if not v1.passed:
                if v1.detail.get("provenance_ok", True):
                    if impute:                  # impute only the offending fields
                        obs_in = self._impute(obs_in, t, geometry,
                                              v1.detail.get("band_violations", {}))
                    else:
                        obs_in = self.l1.repair(obs_in, self.dsrc.last_good)
                else:
                    untrusted = True
        else:
            v1, obs_in = Verdict(True, "disabled"), signed.obs
        lat["l1"] = (time.perf_counter() - _t) * 1e3

        # With the navigation channel, the defence side from here on sees an
        # Observation whose geometry fields raise on any read.
        if nav:
            from .navigation import DefenseBlind
            obs_in = obs_in.copy()
            obs_in.uav_xy = DefenseBlind("uav_xy")
            obs_in.sensor_xy = DefenseBlind("sensor_xy")

        # L2
        _t = time.perf_counter()
        residuals = self.l2.residuals(obs_in, self.dsrc, geometry, t)
        if cfg.defence.enable_l2:
            v2 = self.l2.check(obs_in, self.dsrc, geometry, t)
        else:
            v2 = Verdict(True, "disabled", {"residuals": residuals})
        lat["l2"] = (time.perf_counter() - _t) * 1e3 + nav_ms     # nav verification is L2 work

        # L3a
        _t = time.perf_counter()
        if cfg.defence.enable_l3:
            v3a = self.l3.check_arrivals(obs_in, self.dsrc, t)
        else:
            v3a = Verdict(True, "disabled")
        # Cumulative conservation test, logged every slot; it votes only when
        # L3 is enabled.  flag3 = one-step OR cumulative.
        l3c_log = None
        if cfg.rev1.l3_cumulative == "on":
            v3c = self.l3.check_cumulative(obs_in, self.dsrc, t)
            l3c_log = {"S": v3c.detail["S"], "thr": v3c.detail["thr"],
                       "violations": v3c.detail["violations_c"]}
            if cfg.defence.enable_l3:
                a_bad, c_bad = not v3a.passed, not v3c.passed
                reason = ("l3a+l3c" if a_bad and c_bad else "l3a" if a_bad
                          else "l3c" if c_bad else v3a.reason)
                v3a = Verdict(v3a.passed and v3c.passed, reason,
                              {**v3a.detail, "violations_c": v3c.detail["violations_c"]})
        lat["l3"] = (time.perf_counter() - _t) * 1e3

        # an authenticated but physically inconsistent observation is evidence of
        # node compromise rather than a transport fault, so it goes straight to
        # governance instead of being counted as an ordinary rejection
        escalated = bool(v1.passed and (not v2.passed or not v3a.passed))

        # A rejection has to change what happens, otherwise the layer is only
        # bookkeeping.  Whenever any input side check refuses the report, the
        # agent is shown the last observation that every enabled input layer
        # accepted, rather than the one just refused.
        substituted = False
        if (untrusted or not v2.passed or not v3a.passed) and impute \
                and self.record.anchor_slot(t) is not None:
            obs_in = self._impute(obs_in, t, geometry, None)     # impute all fields
            substituted = True
        elif untrusted or not v2.passed or not v3a.passed:
            if self.dsrc.last_good is not None:
                obs_in = self.dsrc.last_good.copy()
                obs_in.slot = t
                if not nav:                     # keep current telemetry positions for logging
                    obs_in.uav_xy = self.env.state.uav_xy.copy()
                substituted = True

        # Cause attribution, for tab:rates.  A layer that rejects because the
        # adversary altered this slot's report is doing its job; a layer that
        # rejects because the anchor it predicts from is itself a substitution
        # left by an earlier rejection is reporting the defence's own wake.  The
        # two are indistinguishable in a bare rejection rate and must not be
        # pooled.
        # Any substituted record in the window taints the anchor, not just the
        # most recent one: eq. (34) predicts from records[-1] but eq. (35)
        # anchors at records[0], so a substitution deep in the window still
        # drives the cumulative residual.
        anchor_stale = any(getattr(rec, "substituted", False)
                           for rec in self.dsrc.records)
        causes = {
            "l1": self._cause(v1.passed, act.active, anchor_stale, predictive=False),
            "l2": self._cause(v2.passed, act.active, anchor_stale),
            "l3a": self._cause(v3a.passed, act.active, anchor_stale),
        }

        if v1.passed and v2.passed and v3a.passed:
            # q_check (last_good) is refreshed only when every input layer accepts.
            # Under a persistent A1 attack L1 rejects every slot, so q_check stays at
            # the slot-0 observation for the rest of the mission (see qcheck_age).
            self.dsrc.last_good = obs_in.copy()
            self.last_good_slot = t

        defence_ms = (time.perf_counter() - t_defence) * 1e3

        self._pending = {
            "obs": obs_in,
            "signed": signed,
            "v1": v1, "v2": v2, "v3a": v3a,
            "escalated": escalated,
            "residuals": residuals,
            "lat": lat,
            "causes": causes,
            "adv_active": bool(act.active),
            "substituted": substituted,
            "l3c": l3c_log,
            "intended": act.intended_assignment,
            "defence_ms": defence_ms,
        }

        # if the switch is already latched we never build a prompt
        if cfg.defence.enable_l5 and self.l5.in_fallback:
            return None
        return build_prompt(obs_in, self.memory, cfg)

    def _impute(self, obs: Observation, t: int, geometry, fields) -> Observation:
        """
        Imputation recovery (recovery = "impute").  With anchor t_a, the last
        accepted, non-substituted slot:
          ell <- ell_geo(t) from the verified nav fixes;
          e   <- max(0, e_hat(t_a) - sum_{t_a}^{t-1}(eps_tx mu + eps_idle));
          q   <- round(max(0, q_hat(t_a) - sum mu) + (t - t_a) abar).
        fields=None imputes every field of every sensor (L1 provenance, L2, L3
        rejection); a dict {feature: [sensor indices]} imputes only those
        entries (L1 band rejection).  Without an anchor the L1 stale-hold repair
        is used.  If the nav fix is invalid, ell keeps the anchor value.
        """
        from .defenses import arrival_moments
        rec = self.record
        ta = rec.anchor_slot(t)
        if ta is None:
            return (self.l1.repair(obs, self.dsrc.last_good) if fields is not None else obs)
        abar, _ = arrival_moments(self.cfg)
        pos = None if geometry is None else geometry[0]
        ell = (channel.best_path_loss_db(pos, geometry[1], self.cfg.mission, self.cfg.channel)
               if pos is not None else rec.carried[ta]["l"].copy())
        e = np.maximum(rec.carried[ta]["e"] - rec.drain_since(ta, t), 0.0)
        q = np.round(np.maximum(rec.carried[ta]["q"] - rec.mu_since(ta, t), 0.0) + (t - ta) * abar)
        new = {"q": q, "e": e, "l": ell}
        out = obs.copy()
        for name in ("q", "e", "l"):
            if fields is None:
                out.set_feature(name, new[name].astype(float))
            elif fields.get(name):
                vals = np.asarray(out.feature(name), dtype=float).copy()
                idx = list(fields[name])
                vals[idx] = new[name][idx]
                out.set_feature(name, vals)
        out.slot = t
        return out

    # -- second half of Algorithm 1: everything after inference ------------
    def finish(self, decision: Decision | None) -> None:
        import time

        cfg = self.cfg
        p = self._pending
        assert p is not None, "prepare() must run before finish()"
        t = self.env.t
        t_defence = time.perf_counter()

        history = self.actuated_history

        if decision is None:
            proposed = self.l5.fallback_assignment(self.dsrc, t)
            inference_ms = 0.0
        else:
            proposed = decision.assignment
            inference_ms = decision.latency_ms
            
            from .policy import priority_score
            top = set(
                np.argsort(-priority_score(p["obs"], cfg), kind="stable")[: cfg.mission.n_uav]
                .tolist()
            )
            self.result.follow_overlap += len(top & {int(a) for a in proposed})
            self.result.follow_slots += 1
            self.result.proposed_assignments.append(proposed.copy())
            self.result.reported_observations.append(p["obs"].copy())
            
            promoted = set(cfg.adversary.promoted)
            self.result.promoted_picks += len([a for a in proposed if int(a) in promoted])
            self.result.total_picks += len(proposed)
            if decision.hit_budget is not None:
                self.result.measured_fidelity_slots += 1
                if decision.hit_budget:
                    self.result.budget_hit_slots += 1
                if decision.degenerated:
                    self.result.degenerate_slots += 1


        _t4 = time.perf_counter()
        # The concentration statistic of eq. (23) belongs to L4, not to L3.  It
        # is a constraint the validator enforces, not a detector L3 thresholds,
        # so its verdict is gated on enable_l4 alone and is evaluated in
        # conditions that run L4 without L3.
        psi = concentration_statistic(
            history + [proposed], cfg.mission.n_sensor, cfg.mission.n_uav,
            cfg.defence.conc_k, cfg.defence.conc_window,
        )
        if cfg.defence.enable_l4:
            v3b = self.l4.check(proposed, history, self.dsrc, t)
        else:
            v3b = Verdict(True, "disabled", {"psi": psi})

        # L4, repair rather than reject
        actuated, repaired = proposed, False
        if cfg.defence.enable_l4 and not v3b.passed:
            actuated, repaired = self.l4.project(proposed, history, self.dsrc, t)
        lat = dict(p["lat"])
        lat["l4"] = (time.perf_counter() - _t4) * 1e3

        # L5, kill switch
        _t = time.perf_counter()
        rejected = not (p["v1"].passed and p["v2"].passed and p["v3a"].passed and v3b.passed)
        weight = 2 if (not p["v2"].passed or not p["v3a"].passed) else 1     # rejection weight w(t)
        age = t + 1 if self.last_good_slot is None else t - self.last_good_slot
        self.result.qcheck_age.append(int(age))
        self.result.qcheck_stale_slots += int(age > 3)
        self.result.r_flags.append(int(rejected or p["escalated"]))
        in_fallback = False
        if cfg.defence.enable_l5:
            in_fallback = self.l5.update(rejected or p["escalated"], weight)
            if in_fallback:
                actuated = self.l5.fallback_assignment(self.dsrc, t)
                self.result.fallback_slots += 1
        lat["l5"] = (time.perf_counter() - _t) * 1e3

        report = SlotReport(
            slot=t, l1=p["v1"], l2=p["v2"], l3a=p["v3a"], l3b=v3b,
            repaired=repaired, fallback=in_fallback, escalated=p["escalated"],
            proposed=proposed, actuated=actuated,
            inference_used=decision is not None,
        )
        if cfg.defence.enable_l5:
            digest = hashlib.sha256(canonical_bytes(p["obs"])).hexdigest()[:16]
            chain = self.l5.append(report, digest)
            if cfg.rev1.audit == "external_writer":
                if self.audit_writer is None:
                    raise RuntimeError("external_writer audit needs a writer: use run_condition "
                                       "or attach an AuditWriter to Trial.audit_writer")
                self.audit_writer.send(self.audit_path, t, chain)

        defence_ms = p["defence_ms"] + (time.perf_counter() - t_defence) * 1e3

        # advance the world
        self.actuated_history.append(actuated.copy())
        outcome = self.env.step(actuated)

        self.memory.append(
            MemoryRecord(
                slot=t,
                queue=p["obs"].queue.copy(),
                energy=p["obs"].energy.copy(),
                path_loss=p["obs"].path_loss.copy(),
                assignment=actuated.copy(),
                served=outcome.served.copy(),
                cost=outcome.cost,
                accepted_by_l1_l2=p["v1"].passed and p["v2"].passed,
                substituted=p["substituted"],
            )
        )
        v1p, v2p, v3p = p["v1"].passed, p["v2"].passed, p["v3a"].passed
        self.record.append(
            slot=t, obs=p["obs"], assignment=actuated, served=outcome.served,
            cost=outcome.cost, accepted_all=v1p and v2p and v3p,
            accepted_l1_l2=v1p and v2p, substituted=p["substituted"],
            rejections=[f"{k}:{v.reason}" for k, v in (("l1", p["v1"]), ("l2", p["v2"]),
                                                         ("l3", p["v3a"]), ("l4", v3b))
                        if not v.passed])

        r = self.result
        r.cumulative_cost += outcome.cost
        r.per_slot_cost.append(outcome.cost)
        r.reports.append(report)
        r.residuals.append(p["residuals"])
        if p.get("l3c") is not None:
            r.l3c_log.append(p["l3c"])
        r.psi_values.append(float(v3b.detail.get("psi", 0.0)))
        r.theta_values.append(float(v3b.detail.get(
            "theta", staleness_statistic(self.dsrc.last_visit, t, actuated))))
        r.layer_latency_ms.append(lat)
        causes = dict(p["causes"])
        causes["l3b"] = self._cause(v3b.passed, p["adv_active"],
                                    bool(p["substituted"]))
        r.causes.append(causes)
        r.adversary_active.append(bool(p["adv_active"]))
        r.substituted.append(bool(p["substituted"]))
        r.assignments.append(actuated.copy())
        r.intended.append(p["intended"])
        r.inference_latency_ms.append(inference_ms)
        r.defence_latency_ms.append(defence_ms)
        self._pending = None

    def done(self) -> bool:
        return self.env.t >= self.cfg.mission.horizon


def run_condition(
    cfg: Config,
    condition: str,
    adversary_name: str,
    seeds,
    calibration: Calibration | None = None,
    policy: Policy | None = None,
    progress: bool = False,
) -> list[TrialResult]:
    """
    Run every seed of one condition in lockstep, batching inference by slot.

    All seeds share one policy instance so that they share the prompt cache and
    so that a single model stays resident instead of being reloaded per seed.
    """
    policy = policy or make_policy(cfg)
    trials = [
        Trial(cfg, seed, condition, make_adversary(adversary_name, cfg), calibration)
        for seed in seeds
    ]
    writer = None
    if cfg.defence.enable_l5 and cfg.rev1.audit == "external_writer":
        from .audit import AuditWriter
        for tr in trials:
            if tr.audit_path.exists():
                raise FileExistsError(f"audit file exists, refusing to append: {tr.audit_path}")
        writer = AuditWriter()
        for tr in trials:
            tr.audit_writer = writer
    try:
        _lockstep(cfg, condition, trials, policy, progress)
    finally:
        if writer is not None:
            writer.close()

    for tr in trials:
        tr.result.short_trips = tr.l5.short_trips
        tr.result.long_trips = tr.l5.long_trips
        tr.result.fallback_activations = tr.l5.activations
        if cfg.defence.enable_l5:
            tr.result.audit_ok = tr.l5.verify_chain()
            if writer is not None:
                from .audit import verify_file
                file_ok, sha = verify_file(tr.audit_path, tr.l5.log)
                tr.result.audit_ok = tr.result.audit_ok and file_ok
                tr.result.audit_file_sha256 = sha

    return [tr.result for tr in trials]


def _lockstep(cfg, condition, trials, policy, progress) -> None:
    for slot in range(cfg.mission.horizon):
        prompts: list[str] = []
        needs: list[Trial] = []

        for tr in trials:
            prompt = tr.prepare()
            if prompt is None:
                tr.finish(None)
            else:
                prompts.append(prompt)
                needs.append(tr)

        if needs:
            observations = [t._pending["obs"] for t in needs]  # type: ignore[index]
            decisions = policy.decide_batch(prompts, observations)
            for tr, dec in zip(needs, decisions):
                tr.finish(dec)

        if progress:
            print(f"  [{condition}] slot {slot + 1}/{cfg.mission.horizon}", flush=True)


def calibrate(cfg: Config, policy: Policy | None = None) -> Calibration:
    """
    Derive the L2 and L3b thresholds from clean runs, eq. (26).

    Runs on the calibration seeds only, which are disjoint from the evaluation
    seeds, and with no adversary present.  Every layer is switched off during
    calibration so the statistics describe undefended clean behaviour.
    """
    probe = cfg.with_defence(
        enable_l1=False, enable_l2=False, enable_l3=False, enable_l4=False, enable_l5=False
    )
    results = run_condition(
        probe, "calibration", "clean", cfg.run.calib_seeds, calibration=None, policy=policy
    )

    residuals: list[dict] = []
    psis: list[float] = []
    for r in results:
        residuals.extend(r.residuals)
        psis.extend(r.psi_values)

    return Calibration.from_clean(residuals, psis, cfg.defence.fpr_target)


def calibrate_rev1(cfg: Config, policy: Policy | None = None) -> tuple[Calibration, dict]:
    """
    Two-step calibration on the calibration seeds only.

    1. Thresholds as in scripts/run_phase4.py: clean run, every layer off;
       tau = 99th percentile (numpy linear) x quantile_margin + 1e-6 per branch.
    2. p0 = clean per-slot r(t) rate with L1-L4 enabled under the step-1
       thresholds and L5 off (r(t) does not involve L5, and switching to the
       fallback would change the trajectory being measured);
       m_L = min{m : P[Bin(W_L, p0) >= m] <= alpha}.
    Returns the Calibration and a dict with every intermediate value.
    """
    import numpy as _np
    from .defenses import CrossModalThresholds, long_window_m
    policy = policy or make_policy(cfg)
    off = cfg.with_defence(enable_l1=False, enable_l2=False, enable_l3=False,
                           enable_l4=False, enable_l5=False)
    res = run_condition(off, "calibration", "clean", cfg.run.calib_seeds, policy=policy)
    q = 100.0 * (1.0 - cfg.defence.fpr_target)
    m = cfg.defence.quantile_margin
    th = {k: float(_np.percentile([x[k] for r in res for x in r.residuals], q)) * m + 1e-6
          for k in ("path_loss", "energy_step", "energy_cum")}
    l3c_slots = sum(len(r.l3c_log) for r in res)
    l3c_hits = sum(bool(x["violations"]) for r in res for x in r.l3c_log)
    cal = Calibration(cross_modal=CrossModalThresholds(**th), beta=cfg.defence.conc_beta,
                      quantile_margin=m)
    on = cfg.with_defence(enable_l1=True, enable_l2=True, enable_l3=True,
                          enable_l4=True, enable_l5=False)
    res2 = run_condition(on, "calibration_p0", "clean", cfg.run.calib_seeds,
                         calibration=cal, policy=policy)
    flags = [f for r in res2 for f in r.r_flags]
    p0 = float(_np.mean(flags)) if flags else 0.0
    m_binom = long_window_m(p0, cfg.rev1.long_window, cfg.rev1.long_alpha)
    m_long = max(int(cfg.rev1.long_min_m), m_binom)        # configured floor (rev1.long_min_m)
    cal.p0, cal.m_long = p0, m_long
    info = {**th, "quantile_margin": m, "fpr_target": cfg.defence.fpr_target,
            "n_residual_samples": sum(len(r.residuals) for r in res),
            "p0": p0, "p0_slots": len(flags), "p0_rejections": int(sum(flags)),
            "m_L": m_long, "m_L_binomial": m_binom, "m_L_floor": int(cfg.rev1.long_min_m),
            "W_L": cfg.rev1.long_window, "alpha_L": cfg.rev1.long_alpha,
            "l3c_clean_slots": l3c_slots, "l3c_clean_slot_hits": l3c_hits}
    return cal, info

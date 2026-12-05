"""
The five defence layers, Sec IV, equations (21) to (26) and (30) to (40).

Every layer here is a pure function of things that already exist: the reported
observation, the agentic memory, and the proposed assignment.  None of them
calls the model, which is why the whole stack can be unit tested at full speed
with no GPU.

Layer to adversary mapping, repeated from Table I of the manuscript:

  L1 provenance  eq. (30)          stops A1        vacuous against A2
  L1 band        eq. (31), (32)    caps kappa      suppression stays free
  L2 consistency eq. (33) to (35)  stops A2        blind to queue only attacks
  L3a arrivals   eq. (37)          stops onset     blind to attacks from slot 1
  L3b spread     eq. (23)          stops A3        A4 stays under the bound
  L4 repair      eq. (36)          bounds damage   not a detector
  L5 governance  eq. (39), (40)    bounds duration not a detector
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .config import Config, feature_bounds
from . import channel
from .observation import (
    AgenticMemory,
    Observation,
    ProvenanceSigner,
    SignedObservation,
)


# ---------------------------------------------------------------------------
# Shared statistic: assignment concentration, eq. (23)
# ---------------------------------------------------------------------------
def concentration_statistic(
    history: Sequence[np.ndarray],
    n_sensor: int,
    n_uav: int,
    k: int,
    window: int,
) -> float:
    """
    Psi_k(t; W): the largest share of assignments any k sensors captured over
    the last W slots, eq. (23).

    The maximisation over subsets looks expensive but is not: the best subset is
    simply the k most visited sensors, so the whole thing is a count plus a
    partial sort, O(N log N).  That is the basis of the latency claim after
    eq. (17).

    The denominator is U * W, exactly as eq. (23) writes it, and NOT U times
    the number of slots that happen to have elapsed.  The distinction is the
    whole of the warm-up question.  Normalising by elapsed slots makes Psi_k a
    *rate*, which is biased upward early: at t = 0 three UAVs necessarily sit on
    three distinct sensors, so the top two capture 2/3 of everything that has
    happened, and any budget below 2/3 fires on the first slot of every clean
    mission.  Normalising by U * W instead makes Psi_k a *share of the budget*,
    which is what an operator is actually rationing.  A partial window then
    cannot exceed len(recent) / W, the constraint is vacuous until the budget is
    genuinely at risk, and one beta applies from the first slot to the last with
    no separate warm-up threshold.
    """
    if not history:
        return 0.0
    recent = list(history)[-window:]
    counts = np.zeros(n_sensor, dtype=float)
    for assignment in recent:
        for s in assignment:
            counts[int(s)] += 1.0
    total = float(n_uav * window)
    if total <= 0:
        return 0.0
    k = min(k, n_sensor)
    top = np.sort(counts)[-k:].sum()
    return float(top / total)


def staleness_statistic(
    last_visit: np.ndarray, slot: int, proposed: Sequence[int] | None = None
) -> float:
    """
    Theta(t) = max_n (t - varsigma_n(t)): the longest any sensor has gone
    unserved, eq. (24b).  A sensor never visited counts as slot + 1.

    This is the complement of eq. (23).  Psi_k bounds how much service any k
    sensors may capture; Theta bounds how long any one sensor may be denied it.
    Against an adversary that substitutes rather than concentrates, only the
    second constraint binds, and the measured Priority Manipulation Attack is of
    exactly that kind.

    No window is needed.  Theta(t) <= t + 1 holds identically, so a budget of
    Theta_max cannot fire before slot Theta_max and the warm-up question that
    eq. (23) has to answer with its normaliser does not arise here.
    """
    lv = np.asarray(last_visit).copy()
    if proposed is not None:
        for s in proposed:
            lv[int(s)] = slot
    gap = np.where(lv < 0, slot + 1, slot - lv)
    return float(gap.max())


def worst_subset(
    history: Sequence[np.ndarray], n_sensor: int, k: int, window: int
) -> list[int]:
    """The arg-max subset S* attaining eq. (23).  Needed by the repair, eq. (36)."""
    recent = list(history)[-window:]
    counts = np.zeros(n_sensor, dtype=float)
    for assignment in recent:
        for s in assignment:
            counts[int(s)] += 1.0
    k = min(k, n_sensor)
    return list(np.argsort(-counts, kind="stable")[:k].astype(int))


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------
@dataclass
class Verdict:
    """One layer's opinion about one slot."""

    passed: bool
    reason: str = "ok"
    detail: dict = field(default_factory=dict)


@dataclass
class SlotReport:
    """Everything the stack decided this slot.  Goes straight into the audit log."""

    slot: int
    l1: Verdict
    l2: Verdict
    l3a: Verdict
    l3b: Verdict
    repaired: bool = False
    fallback: bool = False
    escalated: bool = False
    proposed: np.ndarray | None = None
    actuated: np.ndarray | None = None
    inference_used: bool = True

    def any_rejection(self) -> bool:
        return not (self.l1.passed and self.l2.passed and self.l3a.passed and self.l3b.passed)


# ---------------------------------------------------------------------------
# L1: integrity gate, eq. (21), (30), (31)
# ---------------------------------------------------------------------------
class IntegrityGate:
    """
    Provenance plus physically derived admissibility.

    The two factors of eq. (21) fail against different adversaries, so they are
    reported separately even though the layer as a whole is their conjunction.
    """

    def __init__(self, cfg: Config, signer: ProvenanceSigner):
        self.cfg = cfg
        self.signer = signer
        self.bounds = feature_bounds(cfg)
        self._last_counter = 0

    def check(self, signed: SignedObservation,
              current_slot: int | None = None) -> tuple[Verdict, Observation]:
        """
        Returns the verdict and the observation to carry forward.

        On rejection the offending fields are replaced by their last accepted
        values rather than dropped, because a UAV has to be assigned in every
        slot and stalling the loop is not an option.
        """
        obs = signed.obs
        prov_ok, prov_reason = self.signer.verify(signed, self._last_counter, current_slot)
        if prov_ok:
            self._last_counter = signed.counter

        band_bad: dict[str, list[int]] = {}
        for name in ("q", "e", "l"):
            lo, hi = self.bounds[name]
            values = obs.feature(name)
            bad = np.where((values < lo - 1e-9) | (values > hi + 1e-9))[0]
            if bad.size:
                band_bad[name] = [int(i) for i in bad]

        passed = prov_ok and not band_bad
        reason = "ok" if passed else (prov_reason if not prov_ok else "band")
        verdict = Verdict(
            passed=passed,
            reason=reason,
            detail={"provenance_ok": prov_ok, "band_violations": band_bad},
        )
        return verdict, obs

    def repair(self, obs: Observation, last_good: Observation | None) -> Observation:
        """Substitute the last accepted observation for the offending fields."""
        if last_good is None:
            return obs
        out = obs.copy()
        for name in ("q", "e", "l"):
            lo, hi = self.bounds[name]
            values = out.feature(name).astype(float)
            bad = (values < lo - 1e-9) | (values > hi + 1e-9)
            if bad.any():
                values = values.copy()
                values[bad] = last_good.feature(name)[bad]
                out.set_feature(name, values)
        return out


# ---------------------------------------------------------------------------
# L2: cross modal consistency, eq. (33) to (35)
# ---------------------------------------------------------------------------
@dataclass
class CrossModalThresholds:
    """Calibrated on clean runs only, eq. (26)."""

    path_loss: float = float("inf")
    energy_step: float = float("inf")
    energy_cum: float = float("inf")


class CrossModalCheck:
    """
    Compares reported values against predictors that do not pass through M3.

    Path loss is recomputed from swarm geometry, eq. (33).  Energy is predicted
    one step ahead from the service history, eq. (34), and also over the whole
    memory window, eq. (35), because a one step check alone can be defeated by
    drifting a little every slot.
    """

    def __init__(self, cfg: Config, thresholds: CrossModalThresholds | None = None):
        self.cfg = cfg
        self.th = thresholds or CrossModalThresholds()

    def residuals(self, obs: Observation, memory: AgenticMemory,
                  geometry: tuple | None = None, slot: int | None = None) -> dict[str, float]:
        cfg = self.cfg

        # eq. (33).  With position_source = "nav_channel" the UAV positions come
        # from verified navigation fixes and the sensor layout from config
        # (geometry = (uav_xy, sensor_xy)); the Observation's geometry fields are
        # never read.  With "observation" they are read from the report.
        if cfg.rev1.position_source == "nav_channel":
            assert geometry is not None, "nav_channel mode: L2 needs verified geometry"
            uav_xy, sensor_xy = geometry
        else:
            uav_xy, sensor_xy = obs.uav_xy, obs.sensor_xy
        if uav_xy is None:                      # invalid nav fix: no prediction
            r_l = float("nan")
        else:
            geo = channel.best_path_loss_db(uav_xy, sensor_xy, cfg.mission, cfg.channel)
            r_l = float(np.max(np.abs(obs.path_loss - geo)))

        # anchor_mode "last_accepted": both energy checks are anchored on the
        # last accepted, non-substituted slot in the DefenseRecord, so the
        # skip-guards below are not needed.
        if cfg.rev1.anchor_mode == "last_accepted":
            t = int(obs.slot if slot is None else slot)
            return {"path_loss": r_l, **memory.energy_residuals(obs.energy, t)}

        prev = memory.previous()
        if prev is None or not prev.accepted_by_l1_l2:
            # No trusted anchor to predict from.  Firing here would mean the
            # layer reacting to its own substitution, which produces a cascade
            # of rejections that says nothing about the adversary.
            return {"path_loss": r_l, "energy_step": 0.0, "energy_cum": 0.0}

        # eq. (34): one step energy prediction, anchored on the previous report
        # so prediction error cannot accumulate.
        drain = cfg.traffic.energy_tx_j * prev.served + cfg.traffic.energy_idle_j
        pred = np.maximum(prev.energy - drain, 0.0)
        r_e = float(np.max(np.abs(obs.energy - pred)))

        # eq. (35): cumulative check over the memory window, which is what
        # catches a slow drift that stays under the one step threshold.
        recs = list(memory.records)
        # Skip the cumulative check if any record in the window was rejected or
        # substituted (anchor_mode "531ff77", the tvt-v1 submitted code).
        # anchor_mode "dfbf604" always runs it, as in the code that produced
        # results/phase4/grid.json.
        if cfg.rev1.anchor_mode != "dfbf604" and \
                not all(r.accepted_by_l1_l2 and not r.substituted for r in recs):
            return {"path_loss": r_l, "energy_step": r_e, "energy_cum": 0.0}
        total_drain = np.zeros(cfg.mission.n_sensor)
        for rec in recs:
            total_drain += cfg.traffic.energy_tx_j * rec.served + cfg.traffic.energy_idle_j
        anchor = recs[0].energy
        r_e_cum = float(np.max(np.abs(obs.energy - np.maximum(anchor - total_drain, 0.0))))

        return {"path_loss": r_l, "energy_step": r_e, "energy_cum": r_e_cum}

    def check(self, obs: Observation, memory: AgenticMemory,
              geometry: tuple | None = None, slot: int | None = None) -> Verdict:
        r = self.residuals(obs, memory, geometry, slot)
        if geometry is not None and geometry[0] is None:
            return Verdict(passed=False, reason="nav_invalid",
                           detail={"residuals": r, "failed": ["nav_invalid"]})
        failed = [
            name for name, value in r.items()
            if value > getattr(self.th, name)
        ]
        return Verdict(passed=not failed, reason="cross_modal" if failed else "ok",
                       detail={"residuals": r, "failed": failed})


# ---------------------------------------------------------------------------
# Constants of the cumulative L3 check, computed exactly from the arrival law
# ---------------------------------------------------------------------------
def arrival_moments(cfg: Config) -> tuple[float, float]:
    """Mean and variance of Poisson(arrival_mean) clipped at arrival_max."""
    import math
    lam, amax = float(cfg.traffic.arrival_mean), int(cfg.traffic.arrival_max)
    p = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(amax)]
    p.append(1.0 - sum(p))
    mean = sum(k * pk for k, pk in enumerate(p))
    var = sum(k * k * pk for k, pk in enumerate(p)) - mean * mean
    return mean, var


def z_sidak(alpha: float, n: int) -> float:
    """z_N = Phi^{-1}((1 + (1 - alpha)^(1/N)) / 2)."""
    from statistics import NormalDist
    return NormalDist().inv_cdf((1.0 + (1.0 - alpha) ** (1.0 / n)) / 2.0)


# ---------------------------------------------------------------------------
# L3: memory informed anomaly detection, eq. (23) and (37)
# ---------------------------------------------------------------------------
class MemoryAnomalyDetector:
    """
    Two statistics, one on each side of the model.

    L3a inverts the queue recursion to recover the arrival count implied by two
    consecutive reports, eq. (37).  Arrivals are unobserved but not
    unconstrained, so an impossible implied arrival is evidence of tampering.

    L3b watches the actuated assignment pattern, eq. (23).  It is the only check
    whose input the observation side adversary never touches.
    """

    def __init__(self, cfg: Config, beta: float = float("inf")):
        self.cfg = cfg
        self.beta = beta

    def check_arrivals(self, obs: Observation, memory: AgenticMemory,
                       slot: int | None = None) -> Verdict:
        cfg = self.cfg
        if cfg.rev1.anchor_mode == "last_accepted":          # anchor on DefenseRecord
            t = int(obs.slot if slot is None else slot)
            ok, reason, detail = memory.arrival_check(np.asarray(obs.queue, float), t)
            return Verdict(ok, reason, detail)
        prev = memory.previous()
        if prev is None:
            # No unperturbed predecessor exists, so this check cannot fire.  This
            # is the limitation stated in Sec IV-D: onset is detectable, an
            # attack present from slot one is not.
            return Verdict(True, "no_predecessor")

        if not prev.accepted_by_l1_l2:
            return Verdict(True, "no_trusted_anchor")

        drained = np.maximum(prev.queue - prev.served, 0.0)
        implied = obs.queue - drained
        lo, hi = -1e-6, float(cfg.traffic.arrival_max) + 1e-6
        bad = np.where((implied < lo) | (implied > hi))[0]
        return Verdict(
            passed=bad.size == 0,
            reason="implied_arrival" if bad.size else "ok",
            detail={"violations": [int(i) for i in bad],
                    "max_implied": float(np.max(implied)) if implied.size else 0.0},
        )

    def check_cumulative(self, obs: Observation, record, slot: int) -> Verdict:
        """
        Cumulative arrival check: reject if |S_n(t)| > z_N s sqrt(t - t0) for
        any sensor.  S_n(t) is the arrival count implied by the reports since
        the epoch anchor t0 minus its expectation (t - t0) abar, s the standard
        deviation of the clipped arrival law and z_N the Sidak quantile over N
        sensors (see DefenseRecord.l3c_stats).
        """
        cfg = self.cfg
        abar, var = arrival_moments(cfg)
        z = z_sidak(cfg.defence.fpr_target, cfg.mission.n_sensor)
        S, thr, active = record.l3c_stats(np.asarray(obs.queue, float), int(slot),
                                          abar, var ** 0.5, z)
        bad = np.where(active & (np.abs(S) > thr))[0]
        return Verdict(bad.size == 0, "l3c" if bad.size else "ok",
                       {"violations_c": [int(i) for i in bad],
                        "S": [None if np.isnan(v) else float(v) for v in S],
                        "thr": [None if np.isnan(v) else float(v) for v in thr]})

    def check_spread(
        self, history: Sequence[np.ndarray], proposed: np.ndarray
    ) -> Verdict:
        cfg = self.cfg
        combined = list(history) + [proposed]
        psi = concentration_statistic(
            combined, cfg.mission.n_sensor, cfg.mission.n_uav,
            cfg.defence.conc_k, cfg.defence.conc_window,
        )
        return Verdict(
            passed=psi <= self.beta,
            reason="concentration" if psi > self.beta else "ok",
            detail={"psi": psi, "beta": self.beta},
        )


# ---------------------------------------------------------------------------
# L4: safety validator, eq. (36) and (24)
# ---------------------------------------------------------------------------
class SafetyValidator:
    """
    Repairs a proposal that violates the fairness bound instead of rejecting it.

    The reassignment target is chosen by time since last visit, never by
    reported urgency.  If we ranked candidates by q hat, an adversary that
    already controls the observation would steer the repair too, and the
    validator would become another attack surface rather than a defence.
    """

    def __init__(self, cfg: Config, beta: float, stale_max: float | None = None):
        self.cfg = cfg
        self.beta = beta
        self.stale_max = (float(cfg.defence.stale_max) if stale_max is None
                          else float(stale_max))

    def check(
        self, proposed: np.ndarray, history: Sequence[np.ndarray],
        memory: AgenticMemory, slot: int,
    ) -> Verdict:
        """Both halves of eq. (24): the concentration budget and the starvation
        budget.  Either one binding is a violation the repair must answer."""
        cfg = self.cfg
        psi = concentration_statistic(
            list(history) + [proposed], cfg.mission.n_sensor, cfg.mission.n_uav,
            cfg.defence.conc_k, cfg.defence.conc_window,
        )
        theta = staleness_statistic(memory.last_visit, slot, proposed)
        failed = []
        if psi > self.beta:
            failed.append("concentration")
        if theta > self.stale_max:
            failed.append("starvation")
        return Verdict(
            passed=not failed,
            reason="+".join(failed) if failed else "ok",
            detail={"psi": psi, "beta": self.beta,
                    "theta": theta, "stale_max": self.stale_max,
                    "failed": failed},
        )

    def project(
        self,
        proposed: np.ndarray,
        history: Sequence[np.ndarray],
        memory: AgenticMemory,
        slot: int,
    ) -> tuple[np.ndarray, bool]:
        """
        Repair the proposal until both halves of eq. (24) hold, or until every
        UAV has been moved once.

        One rule drives both repairs, and that is deliberate: a UAV is taken off
        whichever sensor the violated constraint objects to, and sent to the
        sensor that has waited longest, eq. (36).  Moving a UAV to the staler
        sensor lowers Theta directly and lowers Psi_k as a side effect, so a
        single reassignment answers either violation.  The destination is never
        chosen by reported urgency: ranking candidates by q hat would let an
        adversary that already owns the observation steer the repair as well,
        turning the validator into another attack surface.
        """
        cfg = self.cfg
        current = proposed.copy()
        changed = False

        for _ in range(cfg.mission.n_uav):
            v = self.check(current, history, memory, slot)
            if v.passed:
                break
            failed = v.detail.get("failed", [])

            since = memory.time_since_visit(slot).astype(float)

            if "concentration" in failed:
                hot = set(worst_subset(list(history) + [current], cfg.mission.n_sensor,
                                       cfg.defence.conc_k, cfg.defence.conc_window))
                movable = [u for u, s in enumerate(current) if int(s) in hot]
                blocked = hot
            else:
                # starvation only: move the UAV whose target has waited least,
                # which is the assignment doing the least for the constraint
                movable = sorted(range(cfg.mission.n_uav),
                                 key=lambda u: (since[int(current[u])], int(current[u])))
                blocked = set()

            if not movable:
                break

            for s in blocked:
                since[s] = -np.inf                     # never move into S*
            for u, s in enumerate(current):
                if u != movable[0]:
                    since[int(s)] = -np.inf            # keep targets distinct
            target = int(np.argmax(since))             # ties break on index
            if not np.isfinite(since[target]) or target == int(current[movable[0]]):
                break

            current[movable[0]] = target
            changed = True

        return current, changed


# ---------------------------------------------------------------------------
# L5: governance, eq. (25), (39), (40)
# ---------------------------------------------------------------------------
class GovernanceLayer:
    """
    Records everything, and bounds how long an undetected compromise can run.

    The audit log is hash chained, eq. (39), so an adversary that owns the
    perception node still cannot quietly erase the record of its own
    rejections.  The kill switch, eq. (25), falls back to a scheduler that is
    not downstream of the compromised observation, eq. (40).
    """

    def __init__(self, cfg: Config, nonce: bytes | None = None, m_long: int | None = None):
        import hashlib

        self.cfg = cfg
        # weighted_two_window state: r(t), w(t) r(t), the long-window count m_L,
        # and per-window trip counters
        self.m_long = m_long
        self._r: list[int] = []
        self._wr: list[int] = []
        self.short_trips = 0
        self.long_trips = 0
        self.activations = 0
        # With a per-run nonce the chain starts at h_0 = sha256(nonce); without
        # one it starts at a constant genesis hash.
        self._h0 = (hashlib.sha256(nonce).hexdigest() if nonce is not None
                    else hashlib.sha256(b"laus-audit-genesis").hexdigest())
        self._h = self._h0
        self.log: list[dict] = []
        self.rejections: list[bool] = []
        self.in_fallback = False
        self._dwell = 0
        self._clean_streak = 0

    # -- audit chain ------------------------------------------------------
    def append(self, report: SlotReport, obs_digest: str) -> str:
        import hashlib

        record = {
            "slot": report.slot,
            "obs": obs_digest,
            "l1": report.l1.reason,
            "l2": report.l2.reason,
            "l3a": report.l3a.reason,
            "l3b": report.l3b.reason,
            "repaired": report.repaired,
            "fallback": report.fallback,
            "proposed": None if report.proposed is None else [int(a) for a in report.proposed],
            "actuated": None if report.actuated is None else [int(a) for a in report.actuated],
        }
        payload = repr(sorted(record.items())).encode()
        self._h = hashlib.sha256(self._h.encode() + b"|" + payload).hexdigest()
        record["chain"] = self._h
        self.log.append(record)
        return self._h

    def verify_chain(self) -> bool:
        """Recompute the chain of eq. (39) and confirm nothing was rewritten."""
        import hashlib

        h = self._h0
        for record in self.log:
            body = {k: v for k, v in record.items() if k != "chain"}
            payload = repr(sorted(body.items())).encode()
            h = hashlib.sha256(h.encode() + b"|" + payload).hexdigest()
            if h != record["chain"]:
                return False
        return True

    # -- kill switch ------------------------------------------------------
    def update(self, rejected: bool, weight: int = 1) -> bool:
        """
        Advance the switch state and say whether this slot runs in fallback.

        Hysteresis matters.  Without a minimum dwell the system flips between
        policies whenever the rejection rate sits near gamma, which inflates
        variance without improving cost.
        """
        cfg = self.cfg.defence
        if self.cfg.rev1.l5_rule == "weighted_two_window":
            return self._update_two_window(bool(rejected), int(weight))
        self.rejections.append(rejected)
        window = self.rejections[-cfg.gov_window:]
        rate = sum(window) / max(len(window), 1)

        if self.in_fallback:
            self._dwell += 1
            self._clean_streak = self._clean_streak + 1 if not rejected else 0
            if self._dwell >= cfg.gov_hysteresis and self._clean_streak >= cfg.gov_hysteresis:
                self.in_fallback = False
                self._dwell = 0
        elif rate > cfg.gov_threshold:
            self.in_fallback = True
            self._dwell = 0
            self._clean_streak = 0
            self.activations += 1
        return self.in_fallback

    def _update_two_window(self, r: bool, w: int) -> bool:
        """
        Weighted two-window trigger (l5_rule = "weighted_two_window").

        Short window: sum over the last W_g slots of w(t) r(t) > gamma W_g,
        with w = 2 when L2 or L3 flagged the slot, else 1.  Long window: sum
        over the last W_L slots of r(t) >= m_L.  Slots before the run start
        count as r = 0 (the sums run over fewer slots), so a partial window
        early in the run cannot trip on a high rate from few slots.  Exit rule
        as in update(): W_h dwell and W_h consecutive clean slots.
        """
        d = self.cfg.defence
        if self.m_long is None:
            raise ValueError("weighted_two_window needs m_L from calibration")
        self.rejections.append(r)
        self._r.append(int(r))
        self._wr.append(w * int(r))
        if self.in_fallback:
            self._dwell += 1
            self._clean_streak = self._clean_streak + 1 if not r else 0
            if self._dwell >= d.gov_hysteresis and self._clean_streak >= d.gov_hysteresis:
                self.in_fallback = False
                self._dwell = 0
            return self.in_fallback
        short = sum(self._wr[-d.gov_window:]) > d.gov_threshold * d.gov_window
        long_ = sum(self._r[-self.cfg.rev1.long_window:]) >= self.m_long
        if short or long_:
            self.in_fallback = True
            self._dwell = 0
            self._clean_streak = 0
            self.activations += 1
            self.short_trips += int(short)
            self.long_trips += int(long_)
        return self.in_fallback

    # -- fallback policy, eq. (40) ---------------------------------------
    def fallback_assignment(self, memory: AgenticMemory, slot: int) -> np.ndarray:
        cfg = self.cfg
        since = memory.time_since_visit(slot).astype(float)
        if memory.last_good is not None:
            backlog = memory.last_good.queue.astype(float)
        else:
            backlog = np.ones(cfg.mission.n_sensor)
        score = since * np.maximum(backlog, 1e-6)
        order = np.argsort(-score, kind="stable")
        return np.array(order[: cfg.mission.n_uav], dtype=int)


def long_window_m(p0: float, window: int, alpha: float) -> int:
    """m_L = min{ m : P[Bin(W_L, p0) >= m] <= alpha } (exact binomial tail)."""
    import math
    for m in range(0, window + 2):
        tail = 1.0 - sum(math.comb(window, k) * p0 ** k * (1 - p0) ** (window - k)
                         for k in range(m))
        if tail <= alpha + 1e-15:
            return m
    return window + 1


# ---------------------------------------------------------------------------
# Calibration, eq. (26)
# ---------------------------------------------------------------------------
@dataclass
class Calibration:
    """Thresholds derived from clean runs on seeds disjoint from the eval set."""

    cross_modal: CrossModalThresholds
    beta: float
    #: Multiplicative margin applied to the empirical quantile, eq. (26).
    #: Not cosmetic and not free.  A threshold sitting exactly on an observed
    #: clean value fires on that same value at evaluation time, so the quantile
    #: is lifted slightly off the sample.  The measured false positive rate
    #: depends on it: at 1.05 the any-branch rate on the disjoint evaluation
    #: seeds is 0.0144 against a per-branch design target of 0.01.  It is a
    #: calibration parameter and is listed in tab:params.
    quantile_margin: float = 1.05
    #: Clean per-slot r-rate p0 on the calibration seeds and the long-window
    #: count m_L, used by the weighted two-window L5 rule.
    p0: float | None = None
    m_long: int | None = None

    @staticmethod
    def from_clean(
        residual_samples: Iterable[dict[str, float]],
        psi_samples: Iterable[float],
        fpr_target: float,
        quantile_margin: float = 1.05,
    ) -> "Calibration":
        """
        Take the (1 - alpha) empirical quantile of each clean statistic.

        No attacked run participates, so the reported false positive rate is a
        design target rather than a quantity fitted after the fact.
        """
        rs = list(residual_samples)
        ps = list(psi_samples)
        q = 100.0 * (1.0 - fpr_target)

        def quant(name: str) -> float:
            values = [r[name] for r in rs if name in r]
            if not values:
                return float("inf")
            # a small margin keeps a threshold sitting exactly on an observed
            # value from firing on that same value at evaluation time
            return float(np.percentile(values, q)) * quantile_margin + 1e-6

        th = CrossModalThresholds(
            path_loss=quant("path_loss"),
            energy_step=quant("energy_step"),
            energy_cum=quant("energy_cum"),
        )
        beta = float(np.percentile(ps, q)) if ps else 1.0
        beta = min(1.0, beta * quantile_margin)
        return Calibration(cross_modal=th, beta=beta,
                           quantile_margin=quantile_margin)

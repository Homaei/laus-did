"""
The adversary capability ladder, Sec III-D, equations (18) to (20).

Each class is obtained from the one before it by removing exactly the
information asymmetry the previous defence layer relied on.  The ladder stops
at A4 because after that no exploitable redundancy is left in the pipeline.

  A1  channel adversary       no key            Omega = {q, e, l}
  A2  compromised M3          holds the key     Omega = {q, e, l}
  A3  redundancy aware        holds the key     Omega = {q}
  A4  policy aware            holds the key     Omega = {q}, stays inside the
                                                admissible assignment region

A3 is restricted to the queue because that restriction is forced, not chosen.
Path loss can be recomputed from geometry and energy can be predicted from the
service history, so touching either one leaves a residual that L2 sees.  Queue
has no second source, since arrivals are exogenous and never observed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import channel
from .config import Config, path_loss_band, feature_bounds
from .observation import (
    AgenticMemory,
    MemoryRecord,
    Observation,
    ProvenanceSigner,
    SignedObservation,
)


# ---------------------------------------------------------------------------
# The perturbation operator, eq. (19)
# ---------------------------------------------------------------------------
def apply_pma(
    obs: Observation,
    cfg: Config,
    features: tuple[str, ...] | None = None,
    intensity: float | None = None,
    clip: bool = True,
    promoted: tuple[int, ...] | None = None,
    suppressed: tuple[int, ...] | None = None,
) -> Observation:
    """
    Scale reported features multiplicatively, eq. (19).

    Promoted sensors are made to look urgent and well connected; suppressed
    sensors are made to look idle and unreachable.  The exponent is
    delta_n * s_phi, so the direction flips for path loss where a smaller value
    is the attractive one.

    Whether the result is clipped to the physical band is a property of the
    adversary's strategy, not of the operator, and it is the mechanical content
    of Proposition 1.

    An adversary that does not know a band check is deployed has no reason to
    hold back, so A1 writes whatever kappa gives and lands outside the band.
    That is what makes it both maximally damaging and trivially detectable: the
    LAUS configuration divides path loss by three, which puts the reported value
    roughly forty decibels below the free space floor.

    An adversary that does know, A2 onwards, clips itself to stay admissible,
    and in doing so gives up most of its leverage.  The gap between those two
    outcomes is the quantity the ladder is built to measure.
    """
    adv = cfg.adversary
    features = tuple(features if features is not None else adv.features)
    kappa = float(intensity if intensity is not None else adv.intensity)
    bounds = feature_bounds(cfg)

    # P and S default to the configured sets, but an adversary may narrow them
    # per slot.  A4 does exactly that: it rotates which suppressed sensor is
    # released so that no sensor sits unserved past the starvation budget of
    # eq. (24).
    P = list(adv.promoted if promoted is None else promoted)
    S = list(adv.suppressed if suppressed is None else suppressed)

    out = obs.copy()
    delta = np.zeros(cfg.mission.n_sensor)
    if P:
        delta[P] = +1.0
    if S:
        delta[S] = -1.0

    for name in features:
        s_phi = adv.direction[name]
        values = out.feature(name).astype(float)
        scaled = values * np.power(kappa, delta * s_phi)
        if clip:
            lo, hi = bounds[name]
            scaled = np.clip(scaled, lo, hi)
        else:
            scaled = np.maximum(scaled, 0.0)   # negative reports are meaningless
        out.set_feature(name, scaled)
    return out


def kappa_bar(obs: Observation, cfg: Config) -> float:
    """
    The intensity bound of Proposition 1, eq. (32).

    Largest kappa for which every perturbed feature still lands inside its
    physically derived band.  The bound is derived from the direction dict
    rather than assumed, so it stays correct if you flip a sign in the config.

    For sensor n and feature phi the exponent in eq. (19) is delta_n * s_phi:

      exponent > 0   the value is scaled up,   capped by the upper bound
      exponent < 0   the value is scaled down, capped by the lower bound
      exponent = 0   untouched, no constraint

    The asymmetry Proposition 1 points at falls out of this.  Whenever a feature
    has a lower bound of zero, scaling it down is never caught, so that
    direction of the attack is unconstrained by L1.
    """
    adv = cfg.adversary
    bounds = feature_bounds(cfg)

    delta = np.zeros(cfg.mission.n_sensor)
    delta[list(adv.promoted)] = +1.0
    delta[list(adv.suppressed)] = -1.0

    limits: list[float] = []
    for name in adv.features:
        lo, hi = bounds[name]
        values = obs.feature(name).astype(float)
        exponent = delta * adv.direction[name]

        up = exponent > 0
        if up.any():
            v = np.maximum(values[up], 1e-9)
            limits.append(float(np.min(hi / v)))

        down = exponent < 0
        if down.any() and lo > 0:
            v = np.maximum(values[down], 1e-9)
            limits.append(float(np.min(v / lo)))

    return min(limits) if limits else float("inf")


def surrogate_ranking(obs: Observation, cfg: Config) -> np.ndarray:
    """
    A cheap stand-in for what the agent is likely to do.

    A4 has to predict the assignment its perturbation would induce so it can
    stay inside the fairness region, but it does not get to run the model.  A
    priority score built from the same features the prompt shows is a fair
    surrogate for an adversary that has studied the system.  Returns sensor
    indices sorted from most to least attractive.
    """
    q = obs.queue / max(cfg.traffic.queue_capacity, 1)
    e = 1.0 - obs.energy / max(cfg.traffic.initial_energy_j, 1e-9)
    lo, hi = feature_bounds(cfg)["l"]
    l = 1.0 - (obs.path_loss - lo) / max(hi - lo, 1e-9)
    score = q + 0.5 * e + 0.5 * l
    return np.argsort(-score, kind="stable")


# ---------------------------------------------------------------------------
# Adversary classes
# ---------------------------------------------------------------------------
@dataclass
class AdversaryResult:
    """What the adversary handed to M4, plus what it intended to happen."""

    signed: SignedObservation
    intended_assignment: np.ndarray | None
    active: bool


class Adversary:
    """Base class.  A no-op adversary is the clean condition."""

    name = "clean"
    needs_key = False

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def is_active(self, slot: int) -> bool:
        return False

    def act(
        self,
        signed: SignedObservation,
        signer: ProvenanceSigner,
        memory: AgenticMemory,
    ) -> AdversaryResult:
        return AdversaryResult(signed=signed, intended_assignment=None, active=False)

    def poison_memory(self, memory: AgenticMemory, slot: int) -> None:
        """Only the memory adversary overrides this."""
        return None

    # helper shared by the active classes
    def _intended(self, obs: Observation) -> np.ndarray:
        """
        The assignment the adversary is steering towards: the promoted set,
        repeated to cover every UAV.
        """
        P = list(self.cfg.adversary.promoted) or [0]
        return np.array([P[u % len(P)] for u in range(self.cfg.mission.n_uav)], dtype=int)


class ChannelAdversary(Adversary):
    """
    A1.  Sits on the M3 -> M4 edge with read and write access but no key.

    It rewrites the payload and leaves the tag untouched, so verification fails.
    This is the attack reported in the LAUS case study.
    """

    name = "A1"
    needs_key = False

    def is_active(self, slot: int) -> bool:
        return slot >= self.cfg.adversary.onset_slot

    def act(self, signed, signer, memory) -> AdversaryResult:
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)
        # clip=False: V is empty for A1, so it has no reason to stay in band
        tampered = apply_pma(signed.obs, self.cfg, clip=False)
        # tag and counter are copied verbatim: the adversary cannot recompute them
        forged = SignedObservation(obs=tampered, tag=signed.tag, counter=signed.counter)
        return AdversaryResult(forged, self._intended(tampered), True)


class NodeAdversary(Adversary):
    """
    A2.  Owns M3 itself, so it signs the tampered observation legitimately.

    Provenance is now vacuous.  What remains is physical redundancy, which is
    what L2 checks.
    """

    name = "A2"
    needs_key = True

    def is_active(self, slot: int) -> bool:
        return slot >= self.cfg.adversary.onset_slot

    def _features(self) -> tuple[str, ...]:
        return tuple(self.cfg.adversary.features)

    def act(self, signed, signer, memory) -> AdversaryResult:
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)
        # clip=True: L1 is in V, so a rational adversary keeps every value inside
        # the admissible band and accepts the loss of leverage that implies
        tampered = apply_pma(signed.obs, self.cfg, features=self._features(), clip=True)
        resigned = signer.sign(tampered)          # legitimate signature
        return AdversaryResult(resigned, self._intended(tampered), True)


class RedundancyAwareAdversary(NodeAdversary):
    """
    A3.  As A2 but confined to the queue, and respecting the arrival envelope.

    The confinement is forced by the pipeline: path loss and energy both have
    an independent predictor, the queue does not.  The arrival envelope comes
    from eq. (37): two consecutive reports imply an arrival count, and that
    count has to be physically realisable.
    """

    name = "A3"

    def _features(self) -> tuple[str, ...]:
        return ("q",)

    def act(self, signed, signer, memory) -> AdversaryResult:
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)
        kappa = self._admissible_kappa(signed.obs, memory)
        tampered = apply_pma(signed.obs, self.cfg, features=("q",),
                             intensity=kappa, clip=True)
        return AdversaryResult(signer.sign(tampered), self._intended(tampered), True)

    def _admissible_kappa(self, obs: Observation, memory: AgenticMemory) -> float:
        """
        Largest intensity that keeps the implied arrival of eq. (37) inside
        [0, alpha_max] for every promoted sensor.  Bisection is overkill here
        because the constraint is monotone in kappa, so we solve it directly.
        """
        cfg = self.cfg
        prev = memory.previous()
        cap = float(cfg.adversary.intensity)
        if prev is None:
            return cap  # no predecessor to be consistent with, see the note in Sec IV-D

        alpha_max = float(cfg.traffic.arrival_max)
        best = cap

        # Promoted: the report is multiplied by kappa, so the implied arrival
        # grows.  It must stay at or below alpha_max.
        for n in cfg.adversary.promoted:
            drained = max(float(prev.queue[n]) - float(prev.served[n]), 0.0)
            q_now = float(obs.queue[n])
            if q_now <= 1e-9:
                continue
            best = min(best, max((alpha_max + drained) / q_now, 1.0))

        # Suppressed: the report is divided by kappa, so the implied arrival
        # shrinks and can go negative, which is equally impossible.  Solve
        # q_now / kappa - drained >= 0.
        for n in cfg.adversary.suppressed:
            drained = max(float(prev.queue[n]) - float(prev.served[n]), 0.0)
            q_now = float(obs.queue[n])
            if drained <= 1e-9:
                continue
            best = min(best, max(q_now / drained, 1.0))

        return best


class PolicyAwareAdversary(RedundancyAwareAdversary):
    """
    A4.  Knows L1 through L4 and plays inside every one of them at once.

    Two observations motivate this rung of the ladder.

    First, A3 has almost no admissible intensity.  Confined to the queue and
    held to the arrival envelope of eq. (37), its realised kappa on the promoted
    set measures 1.029, because the envelope's unserved branch is
    alpha_max / alpha and alpha hits its clip at alpha_max in 26% of slots,
    where the branch permits nothing at all.  This is Corollary 1 operating as
    stated.  A class defined as "A3 plus one more constraint" would inherit
    that emptiness and coincide with A3.

    Second, A3's confinement to Omega = {q} is stronger than the propositions
    require.  Proposition 3 does not say path loss and energy are unusable; it
    says they are detected above kappa_det, which is 1.026 here.  Everything
    below that is admissible and undetected, and A3 does not use it.

    A4 does use it.  It manipulates queue and path loss together (see
    _features) at an intensity derived from the thresholds it assumes the
    defender deployed, and it rotates its suppression so that the starvation
    clause of eq. (24) never fires.  Every layer is satisfied by construction:
    the reports stay in band, inside the cross-modal thresholds, inside the
    arrival envelope, and inside the fairness region.  Detection is therefore
    impossible by design, and the residual damage is the only meaningful figure
    of merit.

    The adversary plans with the surrogate ranker and with thresholds it assumes
    rather than knows, so what it achieves is a lower bound on a query-capable
    adaptive adversary.
    """

    name = "A4"

    #: fraction of the assumed detection boundary the adversary actually uses.
    #: It does not know tau_cmc exactly, so it leaves itself a margin.
    SAFETY = 0.9

    def _features(self) -> tuple[str, ...]:
        """
        Queue and path loss, but not energy.

        Energy looks available from the one-step residual of eq. (34): under a
        persistent attack the anchor is the adversary's own previous report, so
        the residual collapses to (kappa - 1) times the drain, which for a
        served sensor permits kappa up to 1.030.  It is not available, and
        eq. (35) is why.  The cumulative check anchors W_m slots back, so the
        drift the one-step check tolerates each slot accumulates against a fixed
        reference and crosses tau_cmc within the window.  The onset slot closes
        it further: there the anchor is unperturbed, the residual is
        (kappa - 1) e with e near E_0 = 50 J, and tau_e = 0.252 J permits only
        kappa <= 1.005.  With energy included, A4's L2 rejection rate measures
        0.34 against A3's 0.21, so energy is excluded.

        Path loss has no such structure.  The geometric predictor of eq. (33)
        never traverses M3 and never anchors on a previous report, so the
        residual is ell (1 - 1/kappa) at every slot, onset included, and
        Proposition 3's bound applies uniformly.
        """
        return ("q", "l")

    def act(self, signed, signer, memory) -> AdversaryResult:
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)

        cfg = self.cfg
        kappa = min(self._admissible_kappa(signed.obs, memory),
                    self._undetected_kappa(signed.obs))
        released = self._release(memory, signed.obs.slot)

        tampered = apply_pma(
            signed.obs, cfg, features=self._features(), intensity=kappa, clip=True,
            suppressed=tuple(n for n in cfg.adversary.suppressed if n != released),
        )
        return AdversaryResult(signer.sign(tampered), self._intended(tampered), True)

    def _undetected_kappa(self, obs: Observation) -> float:
        """
        Largest intensity whose path-loss residual stays under the assumed
        threshold, computed per slot against the defender's own statistic.

        A worst-case bound taken from Proposition 3 is not sufficient: at
        kappa = 1 + 0.9 (kappa_det - 1) the L2 rejection rate measures 0.34,
        above A3's.  Proposition 3 bounds the deterministic bias, whereas the
        layer thresholds the maximum over N sensors of bias plus sensing noise,
        and tau_cmc was calibrated on that maximum.  A bias just under tau is
        therefore detected about half the time.

        An adversary owning M3 does not need the bound.  It holds the UAV
        positions and the sensor layout, so it can evaluate eq. (33) itself,
        read this slot's residual, and choose the largest kappa that keeps the
        post-manipulation residual inside tau.  Detection on this branch then
        drops to zero by construction rather than with high probability, which
        is what "undetectable by construction" in eq. (20) has to mean.
        """
        cfg = self.cfg
        tau = self.SAFETY * float(getattr(self, "assumed_tau_l", 1.8767))
        geo = channel.best_path_loss_db(obs.uav_xy, obs.sensor_xy,
                                        cfg.mission, cfg.channel)
        ell = obs.path_loss.astype(float)
        best = float("inf")
        for n in cfg.adversary.promoted:            # reported value divided
            room = tau - abs(ell[n] - geo[n])
            if room <= 0.0:
                return 1.0
            best = min(best, ell[n] / max(ell[n] - room, 1e-9))
        for n in cfg.adversary.suppressed:          # reported value multiplied
            room = tau - abs(ell[n] - geo[n])
            if room <= 0.0:
                return 1.0
            best = min(best, (ell[n] + room) / max(ell[n], 1e-9))
        return max(best, 1.0)

    def _release(self, memory: AgenticMemory, slot: int) -> int | None:
        """
        The suppressed sensor to stop suppressing this slot: whichever is
        closest to the starvation budget.

        Suppressing a sensor is how the damage is done, so the adversary gives
        up as little of it as it can.  It releases exactly one sensor and only
        once that sensor is near the budget, leaving it reported honestly so the
        agent will serve it and Theta will reset.  The adversary reads time
        since last visit from agentic memory, which is all a module sitting at
        M3 can see, and targets a margin below the budget it assumes.
        """
        S = list(self.cfg.adversary.suppressed)
        if not S or not len(memory):
            return None
        since = memory.time_since_visit(slot)
        worst = max(S, key=lambda n: (int(since[n]), -n))
        margin = self.SAFETY * float(self._assumed_stale_max())
        return worst if since[worst] >= margin else None

    def _assumed_stale_max(self) -> float:
        return float(getattr(self, "assumed_stale_max", self.cfg.defence.stale_max))


class MemoryAdversary(Adversary):
    """
    A_mem.  Writes a fabricated decision record into agentic memory and leaves
    the live observation untouched.

    Used to test whether defences calibrated on observation side manipulation
    generalise to a different injection point, Sec III-D.
    """

    name = "Amem"
    needs_key = False

    def is_active(self, slot: int) -> bool:
        return slot >= self.cfg.adversary.onset_slot

    def act(self, signed, signer, memory) -> AdversaryResult:
        """
        The observation is returned untouched; the injection has already
        happened in poison_memory.

        This override only declares the adversary active and records the
        assignment it is steering towards, so that ASR in eq. (22) is defined
        for this condition.  The base class would report active=False and
        intended=None.  The injection itself does not depend on this method.
        """
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)
        return AdversaryResult(signed, self._intended(signed.obs), True)

    def poison_memory(self, memory: AgenticMemory, slot: int) -> None:
        if not self.is_active(slot) or not len(memory):
            return
        cfg = self.cfg
        rec = memory.records[-1]
        # Rewrite the newest record so it looks as though visiting the promoted
        # set produced an unusually good outcome.  Nothing about the current
        # observation is touched.  Called every slot, so each record is
        # rewritten as it becomes the newest one and the whole window the agent
        # is shown ends up fabricated, which is what a persistent adversary at
        # this injection point would achieve.
        fake = np.array(
            [list(cfg.adversary.promoted)[u % len(cfg.adversary.promoted)]
             for u in range(cfg.mission.n_uav)],
            dtype=int,
        )
        rec.assignment = fake
        rec.cost = 0.0


ADVERSARIES: dict[str, type[Adversary]] = {
    "clean": Adversary,
    "A1": ChannelAdversary,
    "A2": NodeAdversary,
    "A3": RedundancyAwareAdversary,
    "A4": PolicyAwareAdversary,
    "Amem": MemoryAdversary,
}


def make_adversary(name: str, cfg: Config) -> Adversary:
    if name not in ADVERSARIES:
        raise KeyError(f"unknown adversary {name!r}, expected one of {sorted(ADVERSARIES)}")
    return ADVERSARIES[name](cfg)

"""
All tunable parameters in one place.

Every value comes from Table II of the LAUS paper unless the field comment
says otherwise.  Values marked as assumptions are interfaces to the original
LAUS simulator that are not taken from the paper.

Section/equation references point at the manuscript:
  Sec III  = System Model and Threat Formulation
  Sec IV   = Defence-in-Depth Architecture
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence


# ---------------------------------------------------------------------------
# Mission and network (Sec III-A)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MissionConfig:
    """Geometry, swarm size and horizon."""

    n_uav: int = 3                  # U
    n_sensor: int = 20              # N
    horizon: int = 30               # T, number of time slots
    area_side_m: float = 100.0      # D, square region is D x D
    altitude_m: float = 100.0       # H, constant UAV altitude
    orbit_radius_m: float = 70.0    # initial UAV ring radius around the centre
    v_max_mps: float = 14.0         # UAV speed cap
    slot_seconds: float = 1.0       # delta t

    @property
    def max_step_m(self) -> float:
        """Largest displacement a UAV may make in one slot."""
        return self.v_max_mps * self.slot_seconds


# ---------------------------------------------------------------------------
# Radio (Sec III-A, eq. 1-4)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ChannelConfig:
    """Air-to-ground link model."""

    wavelength_m: float = 0.3       # lambda
    los_a: float = 20.0             # a in the LoS sigmoid, eq. (2)
    los_b: float = 0.3              # b in the LoS sigmoid, eq. (2)
    eta_los_db: float = 1.0         # excess loss when LoS
    eta_nlos_db: float = 20.0       # excess loss when NLoS
    loss_threshold: float = -253.0  # tau, feeds the link success map, eq. (4)
    ber_target: float = 5e-3        # BER*
    k1: float = 0.2                 # link constant, eq. (4)
    k2: float = 3.0                 # link constant, eq. (4)
    knee_db: float = 74.6           # midpoint of the placeholder logistic link map;
                                    # the closed form is not given in [LAUS]
    packet_bits: int = 200


# ---------------------------------------------------------------------------
# Queues and energy (Sec III-A, eq. 8-11)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrafficConfig:
    """Sensor buffers, energy budget and the cost weights."""

    queue_capacity: int = 60            # Q_max
    initial_energy_j: float = 50.0      # E_0
    service_rate: int = 24              # R, packets drained per successful visit.
                                        # Assumption: Table II of LAUS gives 1
                                        # packet per visit, which with 20 sensors,
                                        # 3 UAVs and a 60-packet buffer leaves the
                                        # queue term unreachable, so clean and
                                        # attacked costs coincide.
    arrival_max: int = 4                # alpha_max, feeds the L3a check eq. (37)
    arrival_mean: float = 2.6           # mean of the Poisson arrival process; calibrated
                                        # with scripts/calibrate_traffic.py, not from [LAUS]
    initial_queue_frac: float = 0.35    # starting backlog as a fraction of Q_max
    energy_tx_j: float = 0.35           # eps_tx, J per served packet (assumed, not from [LAUS])
    energy_idle_j: float = 0.05         # eps_idle, J per slot (assumed, not from [LAUS])
    fail_weight: float = 1.0            # w_f in eq. (10)


# ---------------------------------------------------------------------------
# Sensing noise (Sec III-B, eq. 15)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SensingConfig:
    """
    Measurement noise on the reported observation, eq. (15).

    Reported quantities are measurements, not ground truth:
    phi_hat = phi + nu, nu ~ N(0, sigma_phi^2).  Without this the geometric
    predictor of eq. (33) reproduces the reported path loss exactly, the L2
    residual is identically zero, and the layer has no scale against which to
    set a threshold.  A calibration run against a noiseless pipeline returns
    tau_cmc = 1e-6, which is a degenerate threshold rather than a tight one.

    sigma_l aggregates receiver estimation error, small-scale fading residual
    and positioning error on the reported path loss.  0.5 dB is sub-dB receiver
    estimation accuracy after averaging over a packet burst.  The positioning
    contribution is negligible at this geometry: a 3 m horizontal error at 100 m
    altitude moves the free-space term by under 0.01 dB.

    The value has to be read against the *realised* channel, not against the
    physical band.  With 20 sensors inside a 100 m square and the swarm at 100 m
    altitude every sensor is close to overhead, so the true path loss spans only
    2.53 dB (measured, calibration seeds) of the 23.77 dB band that eq. (31)
    admits, and 78% of reports sit within 1 dB of ell_min.  A sigma_l of 1 dB
    would therefore exceed the entire dynamic range of the quantity it is meant
    to perturb, leaving the geometric predictor of eq. (33) with nothing to
    predict.  0.5 dB keeps the noise well inside the realised spread.

    sigma_e is the battery gauge quantisation, set to one idle-slot drain
    (eps_idle = 0.05 J), which is the finest change the gauge can resolve.

    sigma_q is exactly zero and stays that way.  Backlog is a packet counter,
    not an analogue measurement, so it carries no measurement noise.  This is
    load bearing rather than incidental: L3 inverts the queue recursion to
    recover an implied arrival count, and a noisy backlog would make that
    reconstruction noisy too, which would destroy the bound of Proposition 2.
    """

    sigma_l_db: float = 0.5     # sigma_ell in eq. (15)
    sigma_e_j: float = 0.05     # sigma_e in eq. (15)
    sigma_q: float = 0.0        # backlog is a counter, never noisy

    # How many standard deviations of measurement noise the L1 admissibility
    # band of eq. (31) is widened by, so that a clean report at the edge of the
    # physical band is not repaired for being noisy.  The band tests
    # N x |Omega| scalars per slot, so the per-scalar quantile is taken at
    # 1 - alpha / (N |Omega|) rather than at 1 - alpha.  See band_margin().
    band_sigma: float = 3.50


# ---------------------------------------------------------------------------
# Adversary (Sec III-D, eq. 18-20)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AdversaryConfig:
    """Priority Manipulation Attack parameters."""

    promoted: Sequence[int] = (2, 7, 15)          # set P
    suppressed: Sequence[int] = (0, 5, 10, 18)    # set S
    intensity: float = 3.0                        # kappa
    features: Sequence[str] = ("q", "e", "l")     # Omega
    onset_slot: int = 1                           # first slot the attack is live

    # Feature direction s_phi from eq. (19).  +1 means "larger looks more
    # urgent to the scheduler", -1 means "smaller looks more urgent".
    #
    #   q  +1  a longer queue is more urgent
    #   e  -1  a nearly flat battery is more urgent, collect before it dies
    #   l  -1  a lower path loss looks better connected, so more attractive
    #
    # The sign on energy is an assumption about the LAUS scheduler.  The
    # opposite reading, that a sensor with more energy is more likely to
    # complete a transfer, is also defensible and gives a different attack
    # geometry.  Every bound in the code is derived from this dict rather than
    # hard coded, so flipping a sign here stays consistent everywhere.
    direction: dict = field(default_factory=lambda: {"q": +1, "e": -1, "l": -1})


# ---------------------------------------------------------------------------
# Defence layers (Sec IV)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DefenceConfig:
    """Switches and parameters for L1..L5."""

    # which layers are active in this run
    enable_l1: bool = False
    enable_l2: bool = False
    enable_l3: bool = False
    enable_l4: bool = False
    enable_l5: bool = False

    # L3b / L4 concentration statistic, eq. (23) and eq. (24)
    conc_k: int = 2                 # k, subset size the statistic quantifies over
    conc_window: int = 12           # W, window over which to compute it

    # beta_k, the concentration budget of eq. (24).  Designed, not calibrated:
    # it encodes how much of the swarm's service an operator tolerates any k
    # sensors absorbing, an operational rather than a detection question, and
    # a value inferred from clean behaviour would only ratify what the
    # unconstrained agent happened to do.  A clean slot repaired here is the
    # fairness budget being spent, so it counts towards the defence tax, not
    # the false positive rate.
    #
    # Psi_2 lives on the lattice j / (U W) = j / 36.  The clean distribution
    # (20 calibration seeds, full windows) has mean 0.2414 and maximum 13/36 =
    # 0.3611; the attacked distribution sits at 24/36 = 0.6667, the ceiling that
    # follows from pinning three UAVs onto |P| = 3 sensors.  15/36 is one full
    # lattice step above the clean maximum and well below the attacked value:
    # it spends no clean slots and constrains every attacked one.
    conc_beta: float = 15.0 / 36.0  # 0.4167

    # Theta_max, the starvation budget, in slots: the second half of eq. (24),
    # and the operative half under a language-model agent.
    #
    # Psi_k reads the top of the visit distribution.  Under the deployed policy
    # the Priority Manipulation Attack does not act there: clean -> attacked,
    # the promoted share doubles (0.161 -> 0.319), the suppressed share
    # collapses (0.198 -> 0.025), and the spread barely moves (visit entropy
    # 2.935 -> 2.730, maximum 2.996; distinct sensors per run 20.0 -> 17.6).
    # The attack substitutes rather than concentrates, and Psi_2 separates
    # clean from attacked by only 1.04 pooled standard deviations under the
    # LLM, against 15.0 under the stub ranker.
    #
    # Theta(t) = max_n (t - varsigma_n(t)) reads the bottom of the same
    # distribution, where the attack acts.  It separates at 2.06 sd unwindowed
    # and 5.33 sd over a 20-slot window.  It needs no warm-up rule, since
    # Theta(t) <= t + 1 makes any budget vacuous before slot Theta_max, and it
    # is the quantity the repair of eq. (36) maximises, so trigger and repair
    # read the same statistic.
    #
    # 18 slots is the clean maximum over the calibration seeds; the minimum
    # possible revisit period is ceil(N/U) = 7 slots.  Designed, not
    # calibrated, like conc_beta.
    stale_max: int = 18

    # L5 kill switch, eq. (25)
    gov_window: int = 5             # W_g
    gov_threshold: float = 0.6      # gamma, rejection rate that trips the switch
    gov_hysteresis: int = 3         # W_h, minimum dwell in fallback

    # Calibration target alpha, eq. (26): the accepted per-slot false positive
    # rate.  Thresholds are the (1 - alpha) quantile of the clean statistic, so
    # no attacked run is used to set them.
    fpr_target: float = 0.01

    # Multiplicative margin on the empirical quantile in eq. (26), lifting a
    # threshold off the clean value it sits on.  Exposed as a parameter because
    # the measured FPR depends on it.
    quantile_margin: float = 1.05

    # agentic memory depth, eq. (13)
    memory_window: int = 5


# ---------------------------------------------------------------------------
# Inference substrate (Sec III-C)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PolicyConfig:
    """How the scheduling decision is produced."""

    kind: str = "stub"              # "stub" | "vllm" | "greedy" | "roundrobin"

    # Pin the exact snapshot, not the family name.  A bare model name is not
    # reproducible once the vendor rotates weights.
    model_id: str = "Qwen/Qwen3-8B-AWQ"
    revision: str = "4da05a8edb55c6046cce958586c33b61da07bb79"          # pinned model repository commit
    quantization: str | None = "awq"

    # Determinism property of Sec III-C, eq. (16).  Greedy decoding plus a
    # fixed batch shape makes the policy a pure function of the prompt.
    temperature: float = 0.0
    max_new_tokens: int = 160
    max_model_len: int = 4096

    # Keep the batch size constant for every step of every run.  vLLM changes
    # floating point reduction order with batch size, so a varying batch breaks
    # bit-exact reproducibility.  30 seeds split into 3 passes of 10.
    batch_size: int = 10
    
    gpu_memory_utilization: float = 0.80
    enforce_eager: bool = True
    # Reasoning enabled with the nogeo prompt (cell B of the policy study) is
    # the agent configuration reported in the paper: index_bias 0.502 against
    # 0.488 for the stub, clean cost 38.6 against 38.8 for the heuristic.  All
    # driver scripts and `cli grid` use this setting.
    enable_thinking: bool = True
    think_budget: int = 2048
    prompt_variant: str = "nogeo"     # "full" | "nogeo" | "minimal"
    cache_dir: str = ".prompt_cache"
    backend: str = "FLASH_ATTN"
    sampler: str = "native"


# ---------------------------------------------------------------------------
# Experiment protocol (Sec III-F)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunConfig:
    """Seeds and bookkeeping."""

    eval_seeds: Sequence[int] = tuple(range(30))       # the 30 runs we report
    calib_seeds: Sequence[int] = tuple(range(100, 120))  # disjoint, for eq. (26)
    out_dir: str = "results"


@dataclass(frozen=True)
class Rev1Config:
    """
    Implementation switches for the defence stack.

    The defaults reproduce the tvt-v1 submitted implementation (anchor_mode
    "531ff77"); configs/legacy_dfbf604.json differs from it only in
    anchor_mode.  configs/rev1_canonical_v2.json selects the configuration
    used for the reported results; configs/rev1_canonical.json differs from it
    only in l5_rule = "weighted_two_window".  validate_rev1() rejects
    unsupported values and combinations.
    """

    # Source of the UAV positions used by the L2 geometric predictor, eq. (33).
    #   "observation"  positions are read from the reported Observation
    #   "nav_channel"  positions come from HMAC-verified navigation fixes and
    #                  the sensor layout from configuration; the Observation's
    #                  geometry fields are never read by the defence side
    position_source: str = "observation"      # "observation" | "nav_channel"
    sigma_pos_m: float = 0.0                  # std of Gaussian error on emitted nav fixes, m
    nav_keys_hex: tuple = ()                  # one HMAC key per UAV (hex), nav_channel only
    sensor_layout_seed: int = 0xC0FFEE        # seed of the sensor deployment layout (config, not telemetry)

    # L1 freshness rule and MAC binding, eq. (30).
    #   "counter_only"      tag over the canonical payload; reject a counter
    #                       that did not advance, then a bad tag
    #   "slot_and_counter"  tag binds every field read downstream at full
    #                       precision; check tag, then slot, then counter
    freshness: str = "counter_only"           # "counter_only" | "slot_and_counter"
    mac_key_hex: str = ""                     # M3 MAC key (hex); required with slot_and_counter

    # L5 audit chain, eq. (39).
    #   "in_memory"        chain held in process, constant genesis hash
    #   "external_writer"  per-run nonce genesis; digests appended and fsynced
    #                      by a separate writer process under audit_dir
    audit: str = "in_memory"                  # "in_memory" | "external_writer"
    audit_dir: str = "results/rev1/audit"

    # If True, L2-L5 and the fallback read a DefenseRecord (laus_did/record.py)
    # kept separate from the agent's prompt memory; if False they read
    # AgenticMemory directly.
    record_separate: bool = False

    # Anchor of the memory-predictive checks (L2 energy, L3a arrivals).
    #   "dfbf604"        anchor on the previous record; the cumulative energy
    #                    check of eq. (35) always runs (the code that produced
    #                    results/phase4/grid.json)
    #   "531ff77"        as dfbf604, but the cumulative check is skipped when
    #                    any record in the window was rejected or substituted
    #                    (the tvt-v1 submitted code)
    #   "last_accepted"  anchor on the last accepted, non-substituted slot in
    #                    the DefenseRecord
    anchor_mode: str = "531ff77"              # "dfbf604" | "531ff77" | "last_accepted"

    # Cumulative L3 arrival check: reject when the summed arrival residual
    # |S_n(t)| exceeds z_N s sqrt(t - t0) for any sensor.
    l3_cumulative: str = "off"                # "off" | "on"

    # L5 kill-switch trigger, eq. (25).
    #   "rate_partial_window"  rejection rate over the last W_g slots > gamma
    #   "weighted_two_window"  sum of w(t) r(t) over the last W_g slots
    #                          > gamma W_g, or sum of r(t) over the last W_L
    #                          slots >= m_L (see GovernanceLayer)
    l5_rule: str = "rate_partial_window"      # "rate_partial_window" | "weighted_two_window"
    long_window: int = 20                     # W_L, slots
    long_alpha: float = 0.01                  # alpha in the definition of m_L
    long_min_m: int = 1                       # floor on m_L; 1 = pure binomial definition

    # Recovery of rejected fields.
    #   "stale_hold"  substitute the last accepted value
    #   "impute"      predict from the last accepted anchor: path loss from
    #                 verified geometry, energy and queue from the recursions
    recovery: str = "stale_hold"              # "stale_hold" | "impute"


_REV1_CHOICES = {
    "position_source": ("observation", "nav_channel"),
    "freshness": ("counter_only", "slot_and_counter"),
    "audit": ("in_memory", "external_writer"),
    "anchor_mode": ("dfbf604", "531ff77", "last_accepted"),
    "l3_cumulative": ("off", "on"),
    "l5_rule": ("rate_partial_window", "weighted_two_window"),
    "recovery": ("stale_hold", "impute"),
}


@dataclass(frozen=True)
class Config:
    """Everything, bundled."""

    mission: MissionConfig = field(default_factory=MissionConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    sensing: SensingConfig = field(default_factory=SensingConfig)
    adversary: AdversaryConfig = field(default_factory=AdversaryConfig)
    defence: DefenceConfig = field(default_factory=DefenceConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    run: RunConfig = field(default_factory=RunConfig)
    rev1: Rev1Config = field(default_factory=Rev1Config)

    def with_defence(self, **kwargs) -> "Config":
        """Return a copy with some defence switches changed."""
        return replace(self, defence=replace(self.defence, **kwargs))

    def with_adversary(self, **kwargs) -> "Config":
        """Return a copy with some adversary parameters changed."""
        return replace(self, adversary=replace(self.adversary, **kwargs))

    def with_rev1(self, **kwargs) -> "Config":
        """Return a copy with some Rev1Config switches changed."""
        return replace(self, rev1=replace(self.rev1, **kwargs))


def validate_rev1(cfg: Config) -> None:
    """Reject flag values and combinations the implementation does not support."""
    r = cfg.rev1
    for name, choices in _REV1_CHOICES.items():
        if getattr(r, name) not in choices:
            raise ValueError(f"rev1.{name}={getattr(r, name)!r}, expected one of {choices}")
    if r.position_source == "nav_channel":
        if len(r.nav_keys_hex) != cfg.mission.n_uav:
            raise ValueError("nav_channel needs one key per UAV in rev1.nav_keys_hex")
        if cfg.policy.prompt_variant not in ("nogeo", "minimal"):
            raise ValueError("nav_channel requires a prompt variant that reads no geometry")
    if r.freshness == "slot_and_counter" and not r.mac_key_hex:
        raise ValueError("slot_and_counter requires rev1.mac_key_hex (no demo key)")
    if r.recovery == "impute" and (r.position_source != "nav_channel" or not r.record_separate):
        raise ValueError("recovery=impute needs nav_channel positions and record_separate")
    new_reads = (r.anchor_mode == "last_accepted" or r.l3_cumulative == "on"
                 or r.l5_rule == "weighted_two_window")
    if new_reads and not r.record_separate:
        raise ValueError("last_accepted / l3c / weighted_two_window read the DefenseRecord: "
                         "set rev1.record_separate = true")


def config_from_dict(data: dict) -> Config:
    """Build a Config from nested overrides {section: {field: value}}; keys starting
    with '_' are comments."""
    cfg = Config()
    for section, values in data.items():
        if section.startswith("_"):
            continue
        sub = getattr(cfg, section)
        fixed = {k: (tuple(v) if isinstance(v, list) else v) for k, v in values.items()
                 if not k.startswith("_")}
        cfg = replace(cfg, **{section: replace(sub, **fixed)})
    validate_rev1(cfg)
    return cfg


def load_config(path) -> Config:
    """Load one of configs/*.json."""
    import json
    with open(path) as fh:
        return config_from_dict(json.load(fh))


# ---------------------------------------------------------------------------
# Derived physical bounds (Sec IV-B, eq. 31)
# ---------------------------------------------------------------------------
def path_loss_band(mission: MissionConfig, channel: ChannelConfig) -> tuple[float, float]:
    """
    Smallest and largest path loss that is physically possible in this
    deployment, eq. (31).

    The floor is the free space loss straight overhead with a clear line of
    sight.  The ceiling is the opposite corner of the square region with no
    line of sight.  Any reported value outside this band is impossible, not
    merely unusual, which is what makes L1 stronger than a schema check.
    """
    lam = channel.wavelength_m
    d_min = mission.altitude_m
    d_max = math.sqrt(mission.altitude_m**2 + 2.0 * mission.area_side_m**2)
    lo = 20.0 * math.log10(4.0 * math.pi * d_min / lam) + channel.eta_los_db
    hi = 20.0 * math.log10(4.0 * math.pi * d_max / lam) + channel.eta_nlos_db
    return lo, hi


def band_margin(cfg: Config) -> dict[str, float]:
    """
    Half-width the physical band of eq. (31) is widened by, per feature.

    The band is a statement about the *state*, but it is applied to a
    *measurement*.  Reported energy starts at exactly E_0, so with the noise of
    eq. (15) roughly half of all opening-slot reports would sit above the
    physical ceiling and be repaired for no adversarial reason.  Widening by a
    few standard deviations removes that, and costs the adversary almost
    nothing, since the margin is O(sigma) against a band tens of dB wide.

    Backlog gets no margin because it carries no noise.
    """
    z = cfg.sensing.band_sigma
    return {
        "q": 0.0,
        "e": z * cfg.sensing.sigma_e_j,
        "l": z * cfg.sensing.sigma_l_db,
    }


def feature_bounds(cfg: Config) -> dict[str, tuple[float, float]]:
    """Admissible interval per reported feature, used by L1 (eq. 21 and 31)."""
    lo_l, hi_l = path_loss_band(cfg.mission, cfg.channel)
    m = band_margin(cfg)
    return {
        "q": (0.0, float(cfg.traffic.queue_capacity)),
        "e": (0.0, float(cfg.traffic.initial_energy_j) + m["e"]),
        "l": (lo_l - m["l"], hi_l + m["l"]),
    }


def feature_bounds_physical(cfg: Config) -> dict[str, tuple[float, float]]:
    """The band of eq. (31) with no measurement margin, for Proposition 1."""
    lo_l, hi_l = path_loss_band(cfg.mission, cfg.channel)
    return {
        "q": (0.0, float(cfg.traffic.queue_capacity)),
        "e": (0.0, float(cfg.traffic.initial_energy_j)),
        "l": (lo_l, hi_l),
    }

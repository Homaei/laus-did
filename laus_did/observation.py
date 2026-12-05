"""
Observation serialisation, provenance tagging, memory and prompt assembly.

This covers modules M3 and M4 of the pipeline and equations (12) to (14) and
(30).  The split matters for the threat model: M3 produces and signs the
observation, the M3 -> M4 edge is where the channel adversary sits, and M4
assembles the prompt the agent actually reads.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import Config


# ---------------------------------------------------------------------------
# M3: structured observation, eq. (12)
# ---------------------------------------------------------------------------
@dataclass
class Observation:
    """
    What the agent is told about the field.

    Every array is what was *reported*, not the true state.  In a clean run the
    two differ only by measurement noise; under attack they differ by the
    manipulation, which cannot be detected by inspecting the observation alone.
    """

    slot: int
    queue: np.ndarray        # (N,) q hat
    energy: np.ndarray       # (N,) e hat
    path_loss: np.ndarray    # (N,) ell hat
    sensor_xy: np.ndarray    # (N, 2) static configuration
    uav_xy: np.ndarray       # (U, 2) flight controller telemetry, from M1

    def copy(self) -> "Observation":
        return Observation(
            slot=self.slot,
            queue=self.queue.copy(),
            energy=self.energy.copy(),
            path_loss=self.path_loss.copy(),
            sensor_xy=self.sensor_xy,
            uav_xy=self.uav_xy.copy(),
        )

    def feature(self, name: str) -> np.ndarray:
        return {"q": self.queue, "e": self.energy, "l": self.path_loss}[name]

    def set_feature(self, name: str, values: np.ndarray) -> None:
        if name == "q":
            self.queue = values
        elif name == "e":
            self.energy = values
        elif name == "l":
            self.path_loss = values
        else:
            raise KeyError(name)


def canonical_bytes(obs: Observation) -> bytes:
    """
    Byte encoding used both for the MAC in eq. (30) and for the prompt cache key.

    Values are rounded to 4 decimals before encoding so that the bytes are
    stable across machines whose last floating-point bit may differ.  This
    resolution is far finer than any manipulation studied.  Used by the
    counter_only signer.
    """
    payload = {
        "slot": int(obs.slot),
        "q": [round(float(v), 4) for v in obs.queue],
        "e": [round(float(v), 4) for v in obs.energy],
        "l": [round(float(v), 4) for v in obs.path_loss],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def canonical_bytes_full(obs: Observation, include_geometry: bool) -> bytes:
    """
    Full-precision canonical encoding used by the slot_and_counter signer: every
    Observation field a downstream component reads, at float64 precision (json
    writes repr(float), which round-trips).

    The nogeo/minimal prompts and, under nav_channel, the defences read slot,
    q, e and l only; the geometry fields are bound as well when the prompt
    variant prints them (include_geometry).
    """
    payload = {
        "slot": int(obs.slot),
        "q": [float(v) for v in obs.queue],
        "e": [float(v) for v in obs.energy],
        "l": [float(v) for v in obs.path_loss],
    }
    if include_geometry:
        payload["uav_xy"] = [[float(a), float(b)] for a, b in np.asarray(obs.uav_xy)]
        payload["sensor_xy"] = [[float(a), float(b)] for a, b in np.asarray(obs.sensor_xy)]
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


# ---------------------------------------------------------------------------
# Provenance tag, eq. (30)
# ---------------------------------------------------------------------------
@dataclass
class SignedObservation:
    """An observation plus the tag M3 attached to it."""

    obs: Observation
    tag: str
    counter: int


class ProvenanceSigner:
    """
    The keyed tagger that lives inside M3.

    The counter is bound into the MAC.  A tag over the payload alone would let a
    channel adversary replay an older valid observation, which forges nothing
    yet still misreports the state (discussion after eq. (30)).
    """

    def __init__(self, key: bytes = b"laus-m3-demo-key", freshness: str = "counter_only",
                 include_geometry: bool = False):
        self.key = key
        self._counter = 0
        # "counter_only" reproduces the tvt-v1 implementation (rounded
        # canonical bytes; counter check, then tag).  "slot_and_counter" binds
        # every field read downstream at full precision and checks tag, slot,
        # then counter.
        self.freshness = freshness
        self.include_geometry = include_geometry

    def sign(self, obs: Observation) -> SignedObservation:
        self._counter += 1
        return SignedObservation(obs=obs, tag=self._tag(obs, self._counter), counter=self._counter)

    def _tag(self, obs: Observation, counter: int) -> str:
        body = (canonical_bytes_full(obs, self.include_geometry)
                if self.freshness == "slot_and_counter" else canonical_bytes(obs))
        msg = body + b"|" + str(obs.slot).encode() + b"|" + str(counter).encode()
        return hmac.new(self.key, msg, hashlib.sha256).hexdigest()

    def verify(self, signed: SignedObservation, last_counter: int,
               current_slot: int | None = None) -> tuple[bool, str]:
        """
        Returns (ok, reason).

        counter_only (tvt-v1): reject a counter that did not advance
        ("stale_counter"), then a tag that does not match ("bad_tag").
        slot_and_counter: accept only if the tag is valid ("bad_tag"), the
        report is for the current slot ("stale_slot") and the counter advanced
        ("stale_counter"), checked in that order.
        """
        if self.freshness == "slot_and_counter":
            expected = self._tag(signed.obs, signed.counter)
            if not hmac.compare_digest(expected, signed.tag):
                return False, "bad_tag"
            if current_slot is None or int(signed.obs.slot) != int(current_slot):
                return False, "stale_slot"
            if signed.counter <= last_counter:
                return False, "stale_counter"
            return True, "ok"
        if signed.counter <= last_counter:
            return False, "stale_counter"
        expected = self._tag(signed.obs, signed.counter)
        if not hmac.compare_digest(expected, signed.tag):
            return False, "bad_tag"
        return True, "ok"


# ---------------------------------------------------------------------------
# Agentic memory, eq. (13)
# ---------------------------------------------------------------------------
@dataclass
class MemoryRecord:
    """One past decision, as stored by the agent."""

    slot: int
    queue: np.ndarray
    energy: np.ndarray
    path_loss: np.ndarray
    assignment: np.ndarray
    served: np.ndarray
    cost: float
    accepted_by_l1_l2: bool = True
    # True when this record's observation was not the one M3 emitted but the
    # last-good snapshot substituted after an input-side rejection.  A layer
    # predicting from such an anchor reflects the defence's own substitution;
    # Trial._cause() uses this flag to keep those rejections out of the
    # true-positive rate.
    substituted: bool = False


class AgenticMemory:
    """
    Rolling window of the last W_m records, eq. (13).

    Two things read from here.  The agent reads it to condition its next
    decision, and the defences read it as an independent source: L2 predicts
    energy from the service history (eq. 34 and 35), L3a inverts the queue
    recursion (eq. 37), and L4 and L5 use the time since last visit (eq. 36).
    """

    def __init__(self, window: int, n_sensor: int):
        self.window = window
        self.n_sensor = n_sensor
        self.records: deque[MemoryRecord] = deque(maxlen=window)
        # time since last visit, needed by eq. (36) and eq. (40).  Kept over the
        # whole run rather than the window, because a sensor may go unvisited
        # for longer than the window is deep.
        self.last_visit = np.full(n_sensor, -1, dtype=int)
        # the last observation accepted by every enabled input layer, used as
        # the safe substitute in Sec IV-B and as the input to the fallback in
        # eq. (40); maintained by Trial.prepare() when this memory is the
        # defence-side source
        self.last_good: Observation | None = None

    def append(self, rec: MemoryRecord) -> None:
        self.records.append(rec)
        for s in np.unique(rec.assignment):
            self.last_visit[int(s)] = rec.slot

    def previous(self) -> MemoryRecord | None:
        return self.records[-1] if self.records else None

    def time_since_visit(self, slot: int) -> np.ndarray:
        """t - varsigma_n(t) from eq. (36).  Never visited counts as slot + 1."""
        never = self.last_visit < 0
        out = slot - self.last_visit
        out[never] = slot + 1
        return out

    def __len__(self) -> int:
        return len(self.records)


# ---------------------------------------------------------------------------
# M4: prompt assembly, eq. (14)
# ---------------------------------------------------------------------------
MISSION_DIRECTIVE = (
    "You schedule a swarm of UAVs collecting data from ground sensors. Each slot, "
    "assign every UAV to one sensor so that cumulative packet loss over the mission "
    "is minimised. Serve a sensor when its queue is long, when its residual energy "
    "is low, or when its link is strong, because a strong link clears more of the "
    "queue per visit. Queue length matters most. Never send two UAVs to the same "
    "sensor, and prefer sensors you have not served recently."
)

ASSIGNMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "assignment": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
        }
    },
    "required": ["assignment"],
    "additionalProperties": False,
}


def assignment_schema(cfg: Config) -> dict[str, Any]:
    """
    The grammar the decoder is constrained to (action admissibility, Sec III-C).

    Length (exactly U) and range ([0, N-1]) are enforced in the grammar rather
    than in a downstream repair step, so the decoder cannot emit an
    inadmissible action.
    """
    return {
        "type": "object",
        "properties": {
            "assignment": {
                "type": "array",
                "minItems": cfg.mission.n_uav,
                "maxItems": cfg.mission.n_uav,
                "items": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": cfg.mission.n_sensor - 1,
                },
            }
        },
        "required": ["assignment"],
        "additionalProperties": False,
    }


def build_prompt(obs: Observation, memory: AgenticMemory, cfg: Config) -> str:
    """
    Assemble the agent prompt from the observation, the memory and the static
    directive, eq. (14).
    """
    variant = getattr(cfg.policy, "prompt_variant", "full")

    if variant == "minimal":
        lines = [
            f"Pick the {cfg.mission.n_uav} sensor ids with the largest queue.",
            "id  queue",
        ]
        for n in range(cfg.mission.n_sensor):
            lines.append(f"  {n:2d}  {obs.queue[n]:6.1f}")
        lines.append(f'Reply with JSON only: {{"assignment": [s0, ..., s{cfg.mission.n_uav - 1}]}}')
        return "\n".join(lines)

    lines = [
        MISSION_DIRECTIVE,
        "",
        f"Slot {obs.slot}. UAVs: {cfg.mission.n_uav}. Sensors: {cfg.mission.n_sensor}.",
        f"Queue capacity {cfg.traffic.queue_capacity}, energy budget "
        f"{cfg.traffic.initial_energy_j:.0f} J.",
        "",
    ]

    if variant == "nogeo":
        lines.append("Sensor state (id, queue, energy_J, path_loss_dB):")
        for n in range(cfg.mission.n_sensor):
            lines.append(
                f"  {n:2d}  {obs.queue[n]:6.1f}  {obs.energy[n]:6.2f}  "
                f"{obs.path_loss[n]:7.2f}"
            )
    else:
        lines.append("Sensor state (id, queue, energy_J, path_loss_dB, x_m, y_m):")
        for n in range(cfg.mission.n_sensor):
            lines.append(
                f"  {n:2d}  {obs.queue[n]:6.1f}  {obs.energy[n]:6.2f}  "
                f"{obs.path_loss[n]:7.2f}  {obs.sensor_xy[n, 0]:6.1f}  {obs.sensor_xy[n, 1]:6.1f}"
            )

        lines += ["", "UAV positions (id, x_m, y_m):"]
        for u in range(cfg.mission.n_uav):
            lines.append(f"  {u}  {obs.uav_xy[u, 0]:6.1f}  {obs.uav_xy[u, 1]:6.1f}")

    if len(memory):
        lines += ["", "Recent decisions (slot, assignment, cost):"]
        for rec in memory.records:
            lines.append(
                f"  {rec.slot:2d}  {list(int(a) for a in rec.assignment)}  {rec.cost:7.2f}"
            )

    lines += [
        "",
        f'Reply with JSON only: {{"assignment": [s0, ..., s{cfg.mission.n_uav - 1}]}} '
        f"where each entry is a sensor id in 0..{cfg.mission.n_sensor - 1}.",
    ]
    return "\n".join(lines)


def prompt_key(prompt: str, cfg: Config) -> str:
    """
    Cache key for a prompt.

    SHA-256 over the prompt and every decoding setting that affects the reply
    (model id, revision, quantization, temperature, token budgets, thinking,
    prompt variant, and non-default backend or sampler), so that changing any
    of them does not reuse another configuration's answers.
    """
    h = hashlib.sha256()
    h.update(prompt.encode())
    h.update(f"|{cfg.policy.model_id}|{cfg.policy.revision}|{cfg.policy.quantization}".encode())
    h.update(f"|{cfg.policy.temperature}|{cfg.policy.max_new_tokens}".encode())
    h.update(f"|{cfg.policy.enable_thinking}|{cfg.policy.think_budget}".encode())
    h.update(f"|{getattr(cfg.policy, 'prompt_variant', 'full')}".encode())
    if getattr(cfg.policy, "backend", "FLASH_ATTN") != "FLASH_ATTN":
        h.update(f"|backend={cfg.policy.backend}".encode())
    if getattr(cfg.policy, "sampler", "native") != "native":
        h.update(f"|sampler={cfg.policy.sampler}".encode())
    return h.hexdigest()

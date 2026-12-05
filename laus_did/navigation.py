"""
Authenticated navigation channel, independent of M3.

Each UAV's navigation unit signs its own position fix with a per-UAV key k_u.
The harness verifies every fix and hands the verified positions straight to the
cross-modal check (L2), so L2 never reads positions from the Observation that
travels on the M3 -> M4 edge.

    NavFix(slot, uav_id, xy, tag),  tag = HMAC-SHA256(k_u, canonical(slot, uav_id, round(xy, 4)))

The fix carries xy at full precision, so that sigma_pos = 0 reproduces the
geometry of position_source = "observation" bit for bit; the tag binds xy
rounded to 4 decimals.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NavFix:
    slot: int
    uav_id: int
    xy: tuple
    tag: str


def nav_canonical(slot: int, uav_id: int, xy) -> bytes:
    payload = {"slot": int(slot), "uav": int(uav_id),
               "xy": [round(float(xy[0]), 4), round(float(xy[1]), 4)]}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def nav_tag(key: bytes, slot: int, uav_id: int, xy) -> str:
    return hmac.new(key, nav_canonical(slot, uav_id, xy), hashlib.sha256).hexdigest()


class NavUnit:
    """The signing side, one key per UAV.  Owned by the environment (the UAVs)."""

    def __init__(self, keys_hex):
        self._keys = [bytes.fromhex(k) for k in keys_hex]

    def emit(self, slot: int, positions: np.ndarray) -> list[NavFix]:
        return [NavFix(int(slot), u, (float(positions[u, 0]), float(positions[u, 1])),
                       nav_tag(self._keys[u], slot, u, positions[u]))
                for u in range(len(self._keys))]


class NavVerifier:
    """The verifying side, held by the harness.  Never handed to an adversary."""

    def __init__(self, keys_hex):
        self._keys = [bytes.fromhex(k) for k in keys_hex]

    def verify(self, fixes, slot: int) -> tuple[np.ndarray | None, str]:
        """Positions (U, 2) if every UAV has exactly one valid fix for this slot,
        else (None, reason)."""
        n_uav = len(self._keys)
        by_uav = {}
        for f in fixes or []:
            if not isinstance(f, NavFix) or f.slot != slot or not (0 <= f.uav_id < n_uav):
                return None, "nav_invalid"
            if f.uav_id in by_uav:
                return None, "nav_invalid"
            expected = nav_tag(self._keys[f.uav_id], f.slot, f.uav_id, f.xy)
            if not hmac.compare_digest(expected, f.tag):
                return None, "nav_invalid"
            by_uav[f.uav_id] = f.xy
        if len(by_uav) != n_uav:
            return None, "nav_invalid"
        return np.array([by_uav[u] for u in range(n_uav)], dtype=float), "ok"


class DefenseBlind:
    """
    Stand-in for Observation.uav_xy / sensor_xy on the defence side in
    nav_channel mode.  Any read raises, which is the runtime assertion that no
    defence takes geometry from the Observation.  copy() is allowed so that the
    Observation can still be copied and logged.
    """

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)

    def copy(self):
        return self

    def _fail(self, *a, **k):
        raise AssertionError(f"a defence read Observation.{self._name} in nav_channel mode")

    __array__ = _fail
    __getitem__ = _fail
    __len__ = _fail
    __iter__ = _fail

    def __getattr__(self, item):
        self._fail()

    def __repr__(self):
        return f"<DefenseBlind {self._name}>"

"""
Air-to-ground link model, Sec III-A, equations (1) to (4).

Nothing in this module is stateful or random.  Given the geometry it returns
the same numbers every time, which matters because the cross-modal check L2
recomputes path loss here and compares it against what the perception module
reported (eq. 33).
"""

from __future__ import annotations

import math

import numpy as np

from .config import ChannelConfig, MissionConfig


def slant_distance(uav_xy: np.ndarray, sensor_xy: np.ndarray, altitude: float) -> np.ndarray:
    """
    3D distance from each UAV to each sensor, first half of eq. (1).

    uav_xy    : (U, 2)
    sensor_xy : (N, 2)
    returns   : (U, N)
    """
    ground = np.linalg.norm(uav_xy[:, None, :] - sensor_xy[None, :, :], axis=-1)
    return np.sqrt(altitude**2 + ground**2)


def elevation_angle_deg(uav_xy: np.ndarray, sensor_xy: np.ndarray, altitude: float) -> np.ndarray:
    """
    Elevation angle in degrees, second half of eq. (1).

    A sensor directly under a UAV gives 90 degrees.  We clamp the horizontal
    distance away from zero so the arctangent stays finite.
    """
    ground = np.linalg.norm(uav_xy[:, None, :] - sensor_xy[None, :, :], axis=-1)
    ground = np.maximum(ground, 1e-9)
    return np.degrees(np.arctan(altitude / ground))


def los_probability(theta_deg: np.ndarray, ch: ChannelConfig) -> np.ndarray:
    """Line of sight probability, eq. (2)."""
    return 1.0 / (1.0 + ch.los_a * np.exp(-ch.los_b * (theta_deg - ch.los_a)))


def path_loss_db(
    uav_xy: np.ndarray,
    sensor_xy: np.ndarray,
    mission: MissionConfig,
    ch: ChannelConfig,
) -> np.ndarray:
    """
    Average path loss per UAV-sensor pair in dB, eq. (3).

    Free space term plus the LoS/NLoS excess losses weighted by the LoS
    probability.  returns (U, N).
    """
    d = slant_distance(uav_xy, sensor_xy, mission.altitude_m)
    theta = elevation_angle_deg(uav_xy, sensor_xy, mission.altitude_m)
    p_los = los_probability(theta, ch)
    free_space = 20.0 * np.log10(4.0 * np.pi * d / ch.wavelength_m)
    return free_space + p_los * ch.eta_los_db + (1.0 - p_los) * ch.eta_nlos_db


def best_path_loss_db(
    uav_xy: np.ndarray,
    sensor_xy: np.ndarray,
    mission: MissionConfig,
    ch: ChannelConfig,
) -> np.ndarray:
    """
    Path loss towards the nearest UAV, the quantity called ell_n in eq. (5).

    This is what the perception module reports and what L2 recomputes
    independently in eq. (33).  returns (N,).
    """
    return path_loss_db(uav_xy, sensor_xy, mission, ch).min(axis=0)


# ---------------------------------------------------------------------------
# Link success, eq. (4)
# ---------------------------------------------------------------------------
def link_success_prob(loss_db: np.ndarray, ch: ChannelConfig) -> np.ndarray:
    """
    Probability that one transmission attempt succeeds, eq. (4).

    Placeholder logistic map.  [LAUS] gives the parameters of this mapping
    (tau, k1, k2, BER target) but not its closed form, so this stand-in has
    the required interface and shape: monotonically decreasing in path loss,
    with range [0, 1].  Numbers that depend on the exact mapping inherit this
    assumption.

    The rest of the codebase relies only on those two properties, both
    asserted in the tests.
    """
    # The knee sits inside the band this deployment actually produces, which is
    # narrow: with the UAVs at 100 m over a 100 m square the slant range only
    # spans 100 to 173 m, so path loss moves by about 5 dB end to end.  A knee
    # placed outside that window makes every link either always succeed or
    # always fail, and the feature stops carrying information.
    mid = ch.knee_db
    steepness = ch.k1 * ch.k2                 # k1 * k2 sets how sharp the knee is
    return 1.0 / (1.0 + np.exp(steepness * (loss_db - mid)))


def assert_link_model_sane(ch: ChannelConfig) -> None:
    """
    Cheap guard so a bad replacement of link_success_prob is caught early
    instead of silently changing every result.
    """
    grid = np.linspace(60.0, 130.0, 200)
    p = link_success_prob(grid, ch)
    assert np.all((p >= 0.0) & (p <= 1.0)), "link success must be a probability"
    assert np.all(np.diff(p) <= 1e-12), "link success must decrease with path loss"


def ring_positions(mission: MissionConfig) -> np.ndarray:
    """
    Starting UAV positions: evenly spaced on a ring around the centre of the
    region, radius taken from the mission config.  Deterministic on purpose so
    that every seed and every condition starts from the same geometry.
    """
    centre = np.array([mission.area_side_m / 2.0, mission.area_side_m / 2.0])
    angles = np.linspace(0.0, 2.0 * math.pi, mission.n_uav, endpoint=False)
    offs = mission.orbit_radius_m * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    return np.clip(centre + offs, 0.0, mission.area_side_m)


def step_towards(
    uav_xy: np.ndarray, target_xy: np.ndarray, max_step_m: float, area_side_m: float
) -> np.ndarray:
    """
    Move each UAV towards its assigned sensor, capped by the per-slot
    displacement limit from Sec III-A.  Positions stay inside the region.
    """
    delta = target_xy - uav_xy
    dist = np.linalg.norm(delta, axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_step_m / np.maximum(dist, 1e-9))
    return np.clip(uav_xy + delta * scale, 0.0, area_side_m)

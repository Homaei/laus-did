"""
The discrete-event simulator, Sec III-A, equations (5) to (11).

One design decision here is load bearing for the whole paper, so it gets a
paragraph rather than a line.

The evaluation uses a paired design: for a given seed, every condition must see
exactly the same environment.  That only holds if the random stream is consumed
in an order that does not depend on the actions taken.  If we drew a coin only
for the sensors a UAV happened to visit, then a condition that schedules
differently would consume the stream differently and the two runs would diverge
for reasons that have nothing to do with the defence.  So we draw the entire
exogenous stream up front, one array of arrivals and one array of link coins for
every (slot, sensor) pair, and index into it.  Actions then select from a fixed
stream instead of advancing it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import channel
from .config import Config


@dataclass
class ExogenousStream:
    """
    Everything random about a run, fixed at seed time.

    arrivals : (T, N) integer packet arrivals, alpha_n(t) in eq. (8)
    coins    : (T, N) uniform draws, zeta_n(t) in eq. (7)
    """

    arrivals: np.ndarray
    coins: np.ndarray
    sensing_l: np.ndarray
    sensing_e: np.ndarray

    @classmethod
    def draw(cls, cfg: Config, seed: int) -> "ExogenousStream":
        rng = np.random.default_rng(seed)
        shape = (cfg.mission.horizon + 1, cfg.mission.n_sensor)
        arrivals = rng.poisson(cfg.traffic.arrival_mean, size=shape)
        # Clip to alpha_max so the implied-arrival check in L3a (eq. 37) has a
        # bound that the clean process actually respects.
        arrivals = np.clip(arrivals, 0, cfg.traffic.arrival_max)
        coins = rng.random(size=shape)

        # Sensing noise, eq. (15).  Drawn from its own generator rather than
        # from `rng`, for two reasons.  The arrival and link streams then do
        # not depend on the noise model; and the noise is indexed by
        # (slot, sensor) rather than consumed in action order, which is the
        # same argument that motivates drawing the whole exogenous stream up
        # front.
        nrng = np.random.default_rng(seed_mix(seed, 2))
        sensing_l = nrng.standard_normal(size=shape)
        sensing_e = nrng.standard_normal(size=shape)
        return cls(arrivals=arrivals, coins=coins,
                   sensing_l=sensing_l, sensing_e=sensing_e)


@dataclass
class TrueState:
    """The state the environment really is in, eq. (5).  Never shown to the agent."""

    queue: np.ndarray        # (N,) q_n(t)
    energy: np.ndarray       # (N,) e_n(t)
    path_loss: np.ndarray    # (N,) ell_n(t), towards the nearest UAV
    uav_xy: np.ndarray       # (U, 2)
    sensor_xy: np.ndarray    # (N, 2), static configuration, not telemetry

    def copy(self) -> "TrueState":
        return TrueState(
            queue=self.queue.copy(),
            energy=self.energy.copy(),
            path_loss=self.path_loss.copy(),
            uav_xy=self.uav_xy.copy(),
            sensor_xy=self.sensor_xy,
        )


@dataclass
class StepOutcome:
    """What one slot produced.  Fed to the memory and to the metrics."""

    served: np.ndarray       # (N,) mu_n(t) from eq. (7)
    failures: np.ndarray     # (N,) nu_n(t), attempted but the link dropped it
    overflow: np.ndarray     # (N,) packets lost to a full buffer
    cost: float              # C(t) from eq. (10)


class Environment:
    """
    Holds the true state and advances it.  Knows nothing about observations,
    adversaries or defences; those live in their own modules so that this one
    can be tested with no LLM and no attacker in the loop.
    """

    def __init__(self, cfg: Config, seed: int):
        self.cfg = cfg
        self.seed = seed
        self.stream = ExogenousStream.draw(cfg, seed)
        self.t = 0
        self.state = self._initial_state()
        # Navigation fixes.  The position error has its own generator, so
        # every other stream is untouched and sigma_pos = 0 adds exactly 0.0.
        self.nav_unit = None
        if cfg.rev1.position_source == "nav_channel":
            from .navigation import NavUnit
            self.nav_unit = NavUnit(cfg.rev1.nav_keys_hex)
            prng = np.random.default_rng(seed_mix(seed, 3))
            self._nav_noise = prng.standard_normal(
                size=(cfg.mission.horizon + 1, cfg.mission.n_uav, 2))

    def nav_fixes(self):
        """Signed fixes from the TRUE position at the start of the current slot."""
        t = min(self.t, self._nav_noise.shape[0] - 1)
        pos = self.state.uav_xy + self.cfg.rev1.sigma_pos_m * self._nav_noise[t]
        return self.nav_unit.emit(self.t, pos)

    # -- setup ------------------------------------------------------------
    def _initial_state(self) -> TrueState:
        cfg = self.cfg
        # Sensor placement is part of the deployment, so it is drawn from a
        # dedicated generator that does not depend on the run seed.  Every seed
        # therefore sees the same field, and only the traffic differs.
        sensor_xy = deployment_sensor_xy(cfg)
        uav_xy = channel.ring_positions(cfg.mission)

        # Initial backlog is drawn from the run seed so that seeds differ, but
        # it is drawn before any action is taken so the pairing still holds.
        init_rng = np.random.default_rng(seed_mix(self.seed, 1))
        hi = max(1, int(cfg.traffic.initial_queue_frac * cfg.traffic.queue_capacity))
        queue = init_rng.integers(hi // 2, hi + 1, size=cfg.mission.n_sensor).astype(float)
        energy = np.full(cfg.mission.n_sensor, float(cfg.traffic.initial_energy_j))
        path_loss = channel.best_path_loss_db(uav_xy, sensor_xy, cfg.mission, cfg.channel)
        return TrueState(
            queue=queue, energy=energy, path_loss=path_loss,
            uav_xy=uav_xy, sensor_xy=sensor_xy,
        )

    # -- dynamics ---------------------------------------------------------
    def step(self, assignment: np.ndarray) -> StepOutcome:
        """
        Advance one slot.

        assignment : (U,) integer sensor index per UAV, the action x(t) of
                     eq. (6) written in compact form.

        Order of operations matters and follows the manuscript: UAVs move first,
        then the link is evaluated at the new geometry, then queues and energy
        update by eq. (8) and eq. (9), then the cost is read off eq. (10).
        """
        cfg = self.cfg
        st = self.state
        n = cfg.mission.n_sensor

        # 1. move each UAV towards its assigned sensor
        target = st.sensor_xy[assignment]
        st.uav_xy = channel.step_towards(
            st.uav_xy, target, cfg.mission.max_step_m, cfg.mission.area_side_m
        )

        # 2. recompute the link at the new geometry
        loss_matrix = channel.path_loss_db(st.uav_xy, st.sensor_xy, cfg.mission, cfg.channel)
        st.path_loss = loss_matrix.min(axis=0)
        success_matrix = channel.link_success_prob(loss_matrix, cfg.channel)

        # 3. who was visited, and did the transmission get through
        visited = np.zeros(n, dtype=bool)
        rho = np.zeros(n)
        for u, s in enumerate(assignment):
            visited[s] = True
            rho[s] = max(rho[s], success_matrix[u, s])

        coins = self.stream.coins[self.t]
        has_energy = st.energy >= cfg.traffic.energy_tx_j
        has_packets = st.queue >= 1.0
        attempted = visited & has_packets & has_energy
        succeeded = attempted & (coins <= rho)

        served = np.where(succeeded, float(cfg.traffic.service_rate), 0.0)
        served = np.minimum(served, st.queue)          # cannot drain more than we hold
        failures = (attempted & ~succeeded).astype(float)

        # 4. queue update, eq. (8).  We keep the pre-truncation backlog because
        #    eq. (10) needs it to count the overflow.
        arrivals = self.stream.arrivals[self.t].astype(float)
        pre_trunc = np.maximum(st.queue - served, 0.0) + arrivals
        overflow = np.maximum(pre_trunc - cfg.traffic.queue_capacity, 0.0)
        st.queue = np.minimum(pre_trunc, float(cfg.traffic.queue_capacity))

        # 5. energy update, eq. (9)
        drain = cfg.traffic.energy_tx_j * served + cfg.traffic.energy_idle_j
        st.energy = np.maximum(st.energy - drain, 0.0)

        # 6. cost for this slot, eq. (10)
        cost = float(np.sum(overflow) + cfg.traffic.fail_weight * np.sum(failures))

        self.t += 1
        return StepOutcome(served=served, failures=failures, overflow=overflow, cost=cost)

    def true_features(self) -> dict[str, np.ndarray]:
        """The three quantities of eq. (5), before any reporting or tampering."""
        return {
            "q": self.state.queue.copy(),
            "e": self.state.energy.copy(),
            "l": self.state.path_loss.copy(),
        }

    def reported_features(self) -> dict[str, np.ndarray]:
        """
        What M3 would emit absent an adversary, eq. (15): the true state plus
        sensing noise.

        This is the quantity the pipeline actually carries.  The adversary of
        eq. (18) scales *this*, not the ground truth, which is why the noise is
        applied here rather than anywhere downstream.

        Backlog passes through untouched.  It is a packet counter, so it has no
        measurement error, and giving it one would put noise inside the queue
        recursion that L3 inverts.
        """
        cfg = self.cfg
        t = min(self.t, self.stream.sensing_l.shape[0] - 1)
        f = self.true_features()
        f["e"] = np.maximum(
            f["e"] + cfg.sensing.sigma_e_j * self.stream.sensing_e[t], 0.0
        )
        f["l"] = f["l"] + cfg.sensing.sigma_l_db * self.stream.sensing_l[t]
        return f


def deployment_sensor_xy(cfg: Config) -> np.ndarray:
    """Sensor coordinates c_n, fixed at deployment from configuration."""
    layout_rng = np.random.default_rng(cfg.rev1.sensor_layout_seed)
    return layout_rng.uniform(0.0, cfg.mission.area_side_m, size=(cfg.mission.n_sensor, 2))


def seed_mix(seed: int, salt: int) -> int:
    """
    Derive an independent generator seed from a run seed.

    Using seed + 1 for a second stream would make run 3's second stream equal
    run 4's first, which quietly correlates runs.  A multiplicative mix avoids
    that and stays reproducible.
    """
    return (seed * 0x9E3779B1 + salt * 0x85EBCA77) % (2**32)

"""
The defence-side record, separate from the agent's prompt memory.

With rev1.record_separate = true, L2, L3, L4, L5 and the fallback read ONLY this
object; AgenticMemory is read only by build_prompt, and the memory adversary
writes only AgenticMemory.  Every array stored here is a private copy, so an
in-place rewrite of an AgenticMemory record cannot reach it.

Contents:
  * last accepted observation per sensor, with its slot;
  * per-slot acceptance flags (accepted by all enabled input layers; accepted by
    L1 and L2; substituted or not);
  * receipts mu per sensor per slot;
  * visit times and actuated history;
  * L3 epoch anchors for the cumulative conservation statistic;
  * rejection history with layer labels.

It also exposes the AgenticMemory read interface (previous(), records,
last_visit, time_since_visit(), last_good) so that the anchoring modes of the
tvt-v1 code ("dfbf604", "531ff77") run on it unchanged.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .config import Config
from .observation import MemoryRecord, Observation


class DefenseRecord:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        n = cfg.mission.n_sensor
        self.window = cfg.defence.memory_window
        self.n_sensor = n
        # AgenticMemory-compatible view (private copies)
        self.records: deque[MemoryRecord] = deque(maxlen=self.window)
        self.last_visit = np.full(n, -1, dtype=int)
        self.last_good: Observation | None = None
        self.actuated: list[np.ndarray] = []
        # per-slot history, index = slot
        self.carried: list[dict] = []        # q, e, l of the observation carried forward
        self.accepted: list[bool] = []       # all enabled input layers passed, not substituted
        self.accepted_l1_l2: list[bool] = []
        self.substituted: list[bool] = []
        self.mu: list[np.ndarray] = []       # receipts
        self.rejections: list[list[str]] = []
        # last accepted observation per sensor, with its slot
        self.last_acc_slot = np.full(n, -1, dtype=int)
        self.last_acc_q = np.zeros(n)
        self.last_acc_e = np.zeros(n)
        self.last_acc_l = np.zeros(n)
        # L3 epoch anchors per sensor (t0 = -1 while no epoch is open)
        self.epoch_t0 = np.full(n, -1, dtype=int)
        self.epoch_q0 = np.zeros(n)
        self.epoch_pending = np.ones(n, dtype=bool)
        self._mu_prefix = [np.zeros(n)]           # prefix sums of receipts

    # -- AgenticMemory-compatible read interface -------------------------
    def previous(self) -> MemoryRecord | None:
        return self.records[-1] if self.records else None

    def time_since_visit(self, slot: int) -> np.ndarray:
        never = self.last_visit < 0
        out = slot - self.last_visit
        out[never] = slot + 1
        return out

    def __len__(self) -> int:
        return len(self.records)

    # -- write ------------------------------------------------------------
    def append(self, *, slot: int, obs: Observation, assignment: np.ndarray,
               served: np.ndarray, cost: float, accepted_all: bool,
               accepted_l1_l2: bool, substituted: bool, rejections: list[str]) -> None:
        assert slot == len(self.carried), "DefenseRecord slots must be appended in order"
        self.records.append(MemoryRecord(
            slot=slot, queue=np.array(obs.queue, dtype=float, copy=True),
            energy=np.array(obs.energy, dtype=float, copy=True),
            path_loss=np.array(obs.path_loss, dtype=float, copy=True),
            assignment=np.array(assignment, copy=True), served=np.array(served, copy=True),
            cost=float(cost), accepted_by_l1_l2=bool(accepted_l1_l2),
            substituted=bool(substituted)))
        for s in np.unique(assignment):
            self.last_visit[int(s)] = slot
        self.carried.append({"q": np.array(obs.queue, dtype=float, copy=True),
                             "e": np.array(obs.energy, dtype=float, copy=True),
                             "l": np.array(obs.path_loss, dtype=float, copy=True)})
        acc = bool(accepted_all and not substituted)
        self.accepted.append(acc)
        self.accepted_l1_l2.append(bool(accepted_l1_l2))
        self.substituted.append(bool(substituted))
        self.mu.append(np.array(served, dtype=float, copy=True))
        self._mu_prefix.append(self._mu_prefix[-1] + self.mu[-1])
        self.rejections.append(list(rejections))
        if acc:
            self.last_acc_slot[:] = slot
            self.last_acc_q = self.carried[slot]["q"].copy()
            self.last_acc_e = self.carried[slot]["e"].copy()
            self.last_acc_l = self.carried[slot]["l"].copy()
            # L3 epochs: an accepted report with q_hat >= Q_max closes the
            # sensor's epoch, which restarts at the NEXT accepted report; the
            # first accepted report after the run start opens one.
            q = self.carried[slot]["q"]
            full = q >= float(self.cfg.traffic.queue_capacity)
            self.epoch_pending[full] = True
            self.epoch_t0[full] = -1
            start = self.epoch_pending & ~full
            self.epoch_t0[start] = slot
            self.epoch_q0[start] = q[start]
            self.epoch_pending[start] = False

    # -- anchoring on the last accepted slot -------------------------------
    def anchor_slot(self, t: int) -> int | None:
        """t_a: most recent slot < t whose observation was accepted by all enabled
        input layers and was not substituted."""
        for s in range(min(t, len(self.accepted)) - 1, -1, -1):
            if self.accepted[s]:
                return s
        return None

    def accepted_at_or_before(self, s: int) -> int | None:
        for x in range(min(s, len(self.accepted) - 1), -1, -1):
            if self.accepted[x]:
                return x
        return None

    def drain_since(self, a: int, t: int) -> np.ndarray:
        """sum_{tau=a}^{t-1} (eps_tx * mu(tau) + eps_idle), accumulated in slot order."""
        tr = self.cfg.traffic
        total = np.zeros(self.n_sensor)
        for tau in range(a, t):
            total += tr.energy_tx_j * self.mu[tau] + tr.energy_idle_j
        return total

    def mu_since(self, a: int, t: int) -> np.ndarray:
        total = np.zeros(self.n_sensor)
        for tau in range(a, t):
            total += self.mu[tau]
        return total

    def energy_residuals(self, e_hat: np.ndarray, t: int) -> dict:
        """One-step and cumulative energy residuals anchored on accepted slots.
        One-step: anchor t_a (skip only if none).  Cumulative: anchor
        t_c = most recent accepted slot <= t - W_m (skip only if none)."""
        out = {"energy_step": 0.0, "energy_cum": 0.0}
        ta = self.anchor_slot(t)
        if ta is not None:
            pred = np.maximum(self.carried[ta]["e"] - self.drain_since(ta, t), 0.0)
            out["energy_step"] = float(np.max(np.abs(e_hat - pred)))
        if t - self.window >= 0:
            tc = self.accepted_at_or_before(t - self.window)
            if tc is not None:
                pred = np.maximum(self.carried[tc]["e"] - self.drain_since(tc, t), 0.0)
                out["energy_cum"] = float(np.max(np.abs(e_hat - pred)))
        return out

    def arrival_check(self, q_hat: np.ndarray, t: int) -> tuple[bool, str, dict]:
        """L3 one-step implied-arrival test, eq. (37), anchored on t_a."""
        amax = float(self.cfg.traffic.arrival_max)
        ta = self.anchor_slot(t)
        if ta is None:
            return True, "no_trusted_anchor", {}
        if ta == t - 1:
            drained = np.maximum(self.carried[ta]["q"] - self.mu[ta], 0.0)
            hi = amax + 1e-6
        else:
            drained = np.maximum(self.carried[ta]["q"] - self.mu_since(ta, t), 0.0)
            hi = (t - ta) * amax + 1e-6
        implied = q_hat - drained
        bad = np.where((implied < -1e-6) | (implied > hi))[0]
        return bad.size == 0, ("l3a" if bad.size else "ok"), {
            "violations": [int(i) for i in bad], "anchor": int(ta),
            "max_implied": float(np.max(implied)) if implied.size else 0.0}

    # -- cumulative conservation statistic ----------------------------------
    def l3c_stats(self, q_hat: np.ndarray, t: int, abar: float, sd: float, z: float):
        """S_n(t) = q_hat(t) - q_hat(t0) + sum_{t0}^{t-1} mu - (t - t0) abar and
        its threshold z * sd * sqrt(t - t0), for sensors with an open epoch and
        t > t0.  Others are NaN."""
        S = np.full(self.n_sensor, np.nan)
        thr = np.full(self.n_sensor, np.nan)
        active = (self.epoch_t0 >= 0) & (t > self.epoch_t0)
        if active.any():
            t0 = self.epoch_t0[active]
            k = (t - t0).astype(float)
            prefix_t = self._mu_prefix[min(t, len(self._mu_prefix) - 1)]
            mu_sum = prefix_t[active] - np.array([self._mu_prefix[a][i] for a, i in
                                                  zip(t0, np.where(active)[0])])
            S[active] = q_hat[active] - self.epoch_q0[active] + mu_sum - k * abar
            thr[active] = z * sd * np.sqrt(k)
        return S, thr, active

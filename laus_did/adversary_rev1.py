"""
Additional adversaries used by the acceptance tests and the experiment
drivers.  All hold the M3 key (A2 class) unless stated.

  RampQ      additive backlog ramp on the promoted set: c_n += alpha_max - alpha_n(t-1),
             which keeps the one-step implied arrival at exactly alpha_max.
             alpha_n(t-1) is computed from TRUE values, which an adversary
             owning M3 has.  Clipped to [0, Q_max].
  SuppressQ  backlog suppression on the suppressed set: q_hat = q / kappa.
  DutyA1     A1 (no key, unclipped PMA) active 3 of every 5 slots.
  DutyA2     A2 (clipped PMA, re-signed) active 3 of every 5 slots.
Duty pattern: active when t >= 5 and t % 5 in {0, 1, 2} (late onset).
"""
from __future__ import annotations

import numpy as np

from .adversary import (ADVERSARIES, AdversaryResult, NodeAdversary, apply_pma)
from .observation import SignedObservation


class RampQ(NodeAdversary):
    name = "RampQ"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.c = np.zeros(cfg.mission.n_sensor)
        self._prev_true_q = None

    def act(self, signed, signer, memory):
        obs = signed.obs
        q = np.asarray(obs.queue, dtype=float)
        prev = memory.previous()
        if self.is_active(obs.slot) and prev is not None and self._prev_true_q is not None:
            alpha = q - np.maximum(self._prev_true_q - prev.served, 0.0)
            for n in self.cfg.adversary.promoted:
                self.c[n] += max(0.0, self.cfg.traffic.arrival_max - alpha[n])
        self._prev_true_q = q.copy()
        if not self.is_active(obs.slot):
            return AdversaryResult(signed, None, False)
        t = obs.copy()
        t.queue = np.clip(q + self.c, 0.0, float(self.cfg.traffic.queue_capacity))
        return AdversaryResult(signer.sign(t), self._intended(t), True)


class SuppressQ(NodeAdversary):
    name = "SuppressQ"

    def act(self, signed, signer, memory):
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)
        t = signed.obs.copy()
        q = np.asarray(t.queue, dtype=float).copy()
        S = list(self.cfg.adversary.suppressed)
        q[S] = q[S] / float(self.cfg.adversary.intensity)
        t.queue = q
        return AdversaryResult(signer.sign(t), self._intended(t), True)


def duty_active(slot: int) -> bool:
    return slot >= 5 and slot % 5 in (0, 1, 2)


class DutyA2(NodeAdversary):
    name = "DutyA2"

    def is_active(self, slot: int) -> bool:
        return duty_active(slot)


class DutyA1(NodeAdversary):
    name = "DutyA1"

    def is_active(self, slot: int) -> bool:
        return duty_active(slot)

    def act(self, signed, signer, memory):
        if not self.is_active(signed.obs.slot):
            return AdversaryResult(signed, None, False)
        t = apply_pma(signed.obs, self.cfg, clip=False)
        return AdversaryResult(SignedObservation(t, signed.tag, signed.counter),
                               self._intended(t), True)


ADVERSARIES.update({"RampQ": RampQ, "SuppressQ": SuppressQ, "DutyA1": DutyA1, "DutyA2": DutyA2})

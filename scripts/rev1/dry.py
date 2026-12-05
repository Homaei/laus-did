"""
Dry LLM path for cache forecasts (forecast_cache.py) and partial calibration
replays: memo lookups only, never decoding, never writing.  The store is opened
read-only.

Per seed (run each seed on its own policy reset): cached decisions are used
until the first miss; from then on the seed is "diverged" and the StubPolicy
answers (only so the simulation can continue).  first_miss_slot is recorded.
"""
from __future__ import annotations

import json
import sqlite3

import numpy as np

from laus_did.observation import prompt_key
from laus_did.policy import Decision, Policy, StubPolicy


class DryPolicy(Policy):
    name = "dry"

    def __init__(self, cfg, store_path):
        super().__init__(cfg)
        self.conn = sqlite3.connect(f"file:{store_path}?mode=ro", uri=True)
        self.stub = StubPolicy(cfg)
        self.reset()

    def reset(self):
        self.diverged = False
        self.first_miss_slot = None
        self.hits = 0
        self.after_miss_calls = 0

    def decide_batch(self, prompts, observations):
        out = []
        for p, o in zip(prompts, observations):
            if not self.diverged:
                row = self.conn.execute("SELECT assignment FROM cache WHERE key = ?",
                                        (prompt_key(p, self.cfg),)).fetchone()
                if row is not None:
                    self.hits += 1
                    out.append(Decision(self._sanitise(json.loads(row[0])), 0.0, True))
                    continue
                self.diverged = True
                self.first_miss_slot = int(o.slot)
            self.after_miss_calls += 1
            out.append(self.stub.decide_batch([p], [o])[0])
        return out

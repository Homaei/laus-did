"""Secondary metrics: ordered ASR, chance levels, TPR denominator, per-run counters, q_check age."""
from __future__ import annotations

import math

from laus_did.config import Config
from laus_did.metrics import (attack_success_rate, attack_success_rate_ordered, attacked_slots,
                              chance_levels, layer_tpr, run_counters, summarise)
from laus_did.policy import StubPolicy
from laus_did.runner import run_condition


def test_chance_levels():
    """Chance ASR for U = 3 of N = 20: 3!/20^3 unordered and 1/20^3 ordered."""
    c = chance_levels(3, 20)
    assert math.isclose(c["order_insensitive"], 6 / 8000) and math.isclose(c["ordered"], 1 / 8000)


def test_ordered_asr_never_exceeds_sorted_and_tpr_uses_attacked_slots():
    """Ordered ASR <= order-insensitive ASR; layer TPR is taken over attacked slots; rejection counters per reason."""
    cfg = Config().with_defence(enable_l1=True)
    res = run_condition(cfg, "A1_L1", "A1", range(4), policy=StubPolicy(cfg))
    assert attack_success_rate_ordered(res) <= attack_success_rate(res)
    n_att = attacked_slots(res)
    assert n_att == 4 * (cfg.mission.horizon - cfg.adversary.onset_slot)
    assert layer_tpr(res, "l1") == 1.0                   # provenance rejects every attacked slot
    c = run_counters(res[0])
    assert c["rejections_by_reason"]["l1:bad_tag"] == cfg.mission.horizon - 1
    s = summarise(res, "A1_L1", 1.0)
    assert s.attacked_slots == n_att and s.r_total == 4 * (cfg.mission.horizon - 1)


def test_qcheck_age_counts_slots_since_last_full_acceptance():
    """qcheck_age is the number of slots since the last fully accepted slot."""
    cfg = Config().with_defence(enable_l1=True)
    r = run_condition(cfg, "A1_L1", "A1", [0], policy=StubPolicy(cfg))[0]
    # A1 is rejected from slot 1 on, so q_check stays at slot 0: age = t
    assert r.qcheck_age == list(range(cfg.mission.horizon))
    assert r.qcheck_stale_slots == sum(a > 3 for a in r.qcheck_age) == cfg.mission.horizon - 4
    c = Config()
    r = run_condition(c, "clean", "clean", [0], policy=StubPolicy(c))[0]
    assert r.qcheck_age == [0] * c.mission.horizon and r.qcheck_stale_slots == 0

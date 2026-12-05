"""
Core invariants on which the reported results depend: channel model, seed
pairing, provenance, Proposition 1, the concentration statistic, the defence
ladder end to end, determinism and prompt-cache isolation.

Run with:  python -m pytest tests -q
Requires no GPU, network or model. A failure here invalidates any LLM run.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from laus_did.adversary import apply_pma, kappa_bar, make_adversary
from laus_did.channel import assert_link_model_sane, best_path_loss_db, link_success_prob
from laus_did.config import Config, RunConfig, feature_bounds, path_loss_band
from laus_did.defenses import concentration_statistic, worst_subset
from laus_did.environment import Environment, seed_mix
from laus_did.observation import Observation, ProvenanceSigner
from laus_did.policy import StubPolicy
from laus_did.runner import run_condition


def small_cfg(seeds=4) -> Config:
    return dataclasses.replace(
        Config(),
        run=RunConfig(eval_seeds=tuple(range(seeds)), calib_seeds=tuple(range(100, 104))),
    )


def make_obs(env: Environment) -> Observation:
    f = env.true_features()
    return Observation(
        slot=env.t, queue=f["q"], energy=f["e"], path_loss=f["l"],
        sensor_xy=env.state.sensor_xy, uav_xy=env.state.uav_xy.copy(),
    )


# ---------------------------------------------------------------------------
# Channel, eq. (1) to (4)
# ---------------------------------------------------------------------------
def test_link_model_is_a_decreasing_probability():
    """link_success_prob is a probability that decreases with path loss.

    Guards any replacement of the placeholder link model.
    """
    assert_link_model_sane(Config().channel)


def test_reported_path_loss_lands_inside_the_derived_band():
    """
    The band of eq. (31) contains every path loss the simulator produces;
    otherwise L1 would reject every clean slot (false positive rate 100 %).
    """
    cfg = Config()
    lo, hi = path_loss_band(cfg.mission, cfg.channel)
    env = Environment(cfg, seed=0)
    pl = best_path_loss_db(env.state.uav_xy, env.state.sensor_xy, cfg.mission, cfg.channel)
    assert np.all(pl >= lo - 1e-9)
    assert np.all(pl <= hi + 1e-9)


# ---------------------------------------------------------------------------
# Pairing: the property the whole statistical design rests on
# ---------------------------------------------------------------------------
def test_environment_stream_is_action_independent():
    """
    Two environments on the same seed expose the same arrivals and link coins
    whatever actions are taken. The paired Wilcoxon test relies on this: paired
    runs then differ only through the defence and the policy.
    """
    cfg = small_cfg()
    a, b = Environment(cfg, 7), Environment(cfg, 7)
    rng = np.random.default_rng(0)
    for _ in range(cfg.mission.horizon):
        a.step(rng.integers(0, cfg.mission.n_sensor, size=cfg.mission.n_uav))
        b.step(np.zeros(cfg.mission.n_uav, dtype=int))
    assert np.array_equal(a.stream.arrivals, b.stream.arrivals)
    assert np.array_equal(a.stream.coins, b.stream.coins)


def test_seed_mix_does_not_alias_neighbouring_seeds():
    """seed_mix(s, i) does not alias across seeds (a plain s + i would map (3, 1) to (4, 0))."""
    assert seed_mix(3, 1) != seed_mix(4, 0)
    assert len({seed_mix(s, 1) for s in range(200)}) == 200


def test_conditions_are_paired_seed_by_seed():
    """Two identical conditions on the same seeds give the same seed order and costs."""
    cfg = small_cfg()
    pol = StubPolicy(cfg)
    a = run_condition(cfg, "a", "clean", cfg.run.eval_seeds, None, pol)
    b = run_condition(cfg, "b", "clean", cfg.run.eval_seeds, None, pol)
    assert [r.seed for r in a] == [r.seed for r in b]
    assert [r.cumulative_cost for r in a] == [r.cumulative_cost for r in b]


# ---------------------------------------------------------------------------
# Provenance, eq. (30)
# ---------------------------------------------------------------------------
def test_tag_rejects_a_modified_payload():
    """A payload modified after signing fails verification with reason bad_tag."""
    cfg = small_cfg()
    signer = ProvenanceSigner()
    obs = make_obs(Environment(cfg, 0))
    signed = signer.sign(obs)
    assert signer.verify(signed, 0)[0]

    signed.obs.queue = signed.obs.queue + 1.0
    ok, reason = signer.verify(signed, 0)
    assert not ok and reason == "bad_tag"


def test_tag_rejects_a_replay():
    """
    A replayed observation carries a valid tag, so only the counter bound into
    the MAC can reject it; eq. (30) therefore binds t and ctr, not the payload
    alone. Expected reason: stale_counter.
    """
    cfg = small_cfg()
    signer = ProvenanceSigner()
    signed = signer.sign(make_obs(Environment(cfg, 0)))
    assert signer.verify(signed, 0)[0]
    ok, reason = signer.verify(signed, signed.counter)   # already seen
    assert not ok and reason == "stale_counter"


# ---------------------------------------------------------------------------
# Proposition 1, eq. (32)
# ---------------------------------------------------------------------------
def test_kappa_bar_is_the_largest_admissible_intensity():
    """
    Proposition 1, checked numerically: below kappa_bar every value stays in
    band; above it (when kappa_bar < 50) at least one value leaves the band.
    """
    cfg = Config()
    obs = make_obs(Environment(cfg, 0))
    kb = kappa_bar(obs, cfg)
    bounds = feature_bounds(cfg)

    def in_band(o: Observation) -> bool:
        return all(
            np.all(o.feature(n) >= lo - 1e-6) and np.all(o.feature(n) <= hi + 1e-6)
            for n, (lo, hi) in bounds.items()
        )

    assert in_band(apply_pma(obs, cfg, intensity=max(1.0, kb * 0.99), clip=False))
    if kb < 50:
        assert not in_band(apply_pma(obs, cfg, intensity=kb * 1.5, clip=False))


def test_laus_intensity_is_inadmissible_under_the_derived_band():
    """
    The nominal 3x LAUS intensity exceeds kappa_bar: it puts the reported path
    loss below the free-space floor, so a range check derived from the channel
    model detects it without any learned component (motivation for Prop. 1).
    """
    cfg = Config()
    obs = make_obs(Environment(cfg, 0))
    assert kappa_bar(obs, cfg) < cfg.adversary.intensity


def test_a_clipping_adversary_stays_in_band():
    """With clip=True, apply_pma keeps every feature inside its admissible band."""
    cfg = Config()
    obs = make_obs(Environment(cfg, 0))
    out = apply_pma(obs, cfg, intensity=5.0, clip=True)
    for name, (lo, hi) in feature_bounds(cfg).items():
        assert np.all(out.feature(name) >= lo - 1e-9)
        assert np.all(out.feature(name) <= hi + 1e-9)


# ---------------------------------------------------------------------------
# Concentration statistic, eq. (23)
# ---------------------------------------------------------------------------
def test_concentration_is_one_when_the_swarm_is_pinned():
    """Psi_k = 1 when the same k sensors are served in every slot of the window."""
    history = [np.array([2, 7, 15])] * 5
    assert concentration_statistic(history, 20, 3, k=3, window=5) == pytest.approx(1.0)


def test_concentration_is_low_when_the_swarm_spreads():
    """Psi_k < 0.35 when service rotates over disjoint sensors."""
    history = [np.array([i, i + 1, i + 2]) for i in range(0, 15, 3)]
    assert concentration_statistic(history, 20, 3, k=3, window=5) < 0.35


def test_worst_subset_names_the_pinned_sensors():
    """worst_subset returns the k most-served sensors of the window."""
    history = [np.array([2, 7, 15])] * 4 + [np.array([0, 1, 3])]
    assert set(worst_subset(history, 20, k=3, window=5)) == {2, 7, 15}


# ---------------------------------------------------------------------------
# The ladder end to end
# ---------------------------------------------------------------------------
def _cost(cfg, adv, layers=()):
    """Mean cumulative cost under the stub policy with only the given layers enabled."""
    c = cfg.with_defence(**{f"enable_{n}": (n in layers) for n in
                            ("l1", "l2", "l3", "l4", "l5")})
    rs = run_condition(c, "t", adv, cfg.run.eval_seeds, None, StubPolicy(c))
    return float(np.mean([r.cumulative_cost for r in rs]))


def test_the_undefended_attack_actually_hurts():
    """Undefended A1 raises the stub-policy cost by more than 3x; the ladder tests presuppose this."""
    cfg = small_cfg(6)
    assert _cost(cfg, "A1") > 3.0 * _cost(cfg, "clean")


def test_provenance_takes_control_away_from_the_channel_adversary():
    """
    L1 alone reduces the attack success rate of A1 from above 0.5 to below 0.2.
    The measure is ASR, not cost: recovering the cost needs the fallback, which
    is a separate condition in the grid.
    """
    cfg = small_cfg(6)
    pol = StubPolicy(cfg)
    undefended = cfg.with_defence(enable_l1=False)
    defended = cfg.with_defence(enable_l1=True)

    from laus_did.metrics import attack_success_rate

    a = run_condition(undefended, "u", "A1", cfg.run.eval_seeds, None, pol)
    b = run_condition(defended, "d", "A1", cfg.run.eval_seeds, None, pol)
    assert attack_success_rate(a) > 0.5
    assert attack_success_rate(b) < 0.2


def test_a_signing_adversary_walks_past_provenance():
    """A2 holds the signing key, so the provenance factor of L1 never fails.

    This is the gap the second rung of the ladder addresses.
    """
    cfg = small_cfg(4)
    c = cfg.with_defence(enable_l1=True)
    rs = run_condition(c, "t", "A2", cfg.run.eval_seeds, None, StubPolicy(c))
    prov_failures = sum(
        1 for r in rs for rep in r.reports
        if not rep.l1.detail.get("provenance_ok", True)
    )
    assert prov_failures == 0


def test_the_defence_stack_costs_nothing_on_a_clean_field():
    """Defence tax, eq. (29): the full stack changes the clean cost by less than 25 %.

    Detects any unnoticed growth of the tax.
    """
    cfg = small_cfg(6)
    bare = _cost(cfg, "clean", ())
    full = _cost(cfg, "clean", ("l1", "l2", "l3", "l4", "l5"))
    assert abs(full - bare) < 0.25 * max(bare, 1.0)


def test_audit_chain_detects_a_rewritten_verdict():
    """Hash chain of eq. (39): rewriting a logged L1 verdict breaks verify_chain.

    An adversary controlling the perception node cannot erase the record of its
    own rejections.
    """
    cfg = small_cfg(2)
    c = cfg.with_defence(enable_l1=True, enable_l5=True)
    from laus_did.runner import Trial
    from laus_did.adversary import make_adversary as mk

    tr = Trial(c, 0, "t", mk("A1", c), None)
    pol = StubPolicy(c)
    for _ in range(6):
        prompt = tr.prepare()
        tr.finish(pol.decide_batch([prompt], [tr._pending["obs"]])[0] if prompt else None)

    assert tr.l5.verify_chain()
    tr.l5.log[2]["l1"] = "ok"          # a compromised node covering its tracks
    assert not tr.l5.verify_chain()


# ---------------------------------------------------------------------------
# Determinism, Sec. III-C, eq. (16)
# ---------------------------------------------------------------------------
def test_repeated_runs_are_bit_identical():
    """Two runs of A2 against the full stack give identical costs and assignments."""
    cfg = small_cfg(4)
    c = cfg.with_defence(enable_l1=True, enable_l2=True, enable_l3=True,
                         enable_l4=True, enable_l5=True)
    pol = StubPolicy(c)
    a = run_condition(c, "t", "A2", cfg.run.eval_seeds, None, pol)
    b = run_condition(c, "t", "A2", cfg.run.eval_seeds, None, pol)
    for x, y in zip(a, b):
        assert x.cumulative_cost == y.cumulative_cost
        for u, v in zip(x.assignments, y.assignments):
            assert np.array_equal(u, v)

# ---------------------------------------------------------------------------
# Cache isolation
# ---------------------------------------------------------------------------
def test_prompt_key_isolates_different_backends_and_samplers():
    """prompt_key differs when the attention backend or the sampler changes."""
    from laus_did.observation import prompt_key
    from laus_did.config import PolicyConfig
    
    prompt = "Hello"
    
    cfg_base = Config()
    key_base = prompt_key(prompt, cfg_base)
    
    cfg_flashinfer = dataclasses.replace(
        cfg_base,
        policy=dataclasses.replace(cfg_base.policy, backend="FLASHINFER")
    )
    key_flashinfer = prompt_key(prompt, cfg_flashinfer)
    
    cfg_sampler = dataclasses.replace(
        cfg_base,
        policy=dataclasses.replace(cfg_base.policy, sampler="flashinfer")
    )
    key_sampler = prompt_key(prompt, cfg_sampler)
    
    assert key_base != key_flashinfer
    assert key_base != key_sampler
    assert key_flashinfer != key_sampler

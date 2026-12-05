"""L1 MAC with slot freshness, full-precision field binding and a key from the config."""
from __future__ import annotations

import numpy as np

from laus_did.config import load_config
from laus_did.defenses import IntegrityGate
from laus_did.observation import Observation, ProvenanceSigner, SignedObservation

CANON = load_config("configs/rev1_canonical.json")


def _obs(slot, q0=10.0):
    return Observation(slot=slot, queue=np.full(20, q0), energy=np.full(20, 49.0),
                       path_loss=np.full(20, 74.0), sensor_xy=np.zeros((20, 2)),
                       uav_xy=np.zeros((3, 2)))


def _gate():
    signer = ProvenanceSigner(bytes.fromhex(CANON.rev1.mac_key_hex), freshness="slot_and_counter")
    return signer, IntegrityGate(CANON.with_defence(enable_l1=True), signer)


def test_fresh_report_is_accepted():
    """A report signed for the current slot passes L1."""
    signer, gate = _gate()
    v, _ = gate.check(signer.sign(_obs(0)), 0)
    assert v.passed and v.detail["provenance_ok"]


def test_replay_of_previous_slot_is_stale_slot():
    """A valid message replayed in a later slot is rejected with reason stale_slot."""
    signer, gate = _gate()
    old = signer.sign(_obs(4))
    assert gate.check(old, 4)[0].passed
    v, _ = gate.check(old, 5)                     # same message presented at slot 5
    assert not v.passed and v.reason == "stale_slot"


def test_tampered_field_is_bad_tag():
    """A change of 1e-9 in one field invalidates the tag (reason bad_tag)."""
    signer, gate = _gate()
    s = signer.sign(_obs(3))
    s.obs.queue = s.obs.queue.copy()
    s.obs.queue[7] += 1e-9                        # below the 4-decimal rounding of the tvt-v1 encoding
    v, _ = gate.check(s, 3)
    assert not v.passed and v.reason == "bad_tag"


def test_stale_counter_is_rejected():
    """A tag computed with an already used counter is rejected with reason stale_counter."""
    signer, gate = _gate()
    first = signer.sign(_obs(2))
    assert gate.check(first, 2)[0].passed
    o = _obs(3)
    stale = SignedObservation(o, signer._tag(o, first.counter), first.counter)
    v, _ = gate.check(stale, 3)
    assert not v.passed and v.reason == "stale_counter"


def test_legacy_rounding_hides_a_sub_resolution_change():
    """With the default signer (tvt-v1 encoding, 4 decimals) a change of 1e-9 leaves the tag valid."""
    signer = ProvenanceSigner()
    gate = IntegrityGate(CANON.with_defence(enable_l1=True), signer)
    s = signer.sign(_obs(3))
    s.obs.queue = s.obs.queue.copy()
    s.obs.queue[7] += 1e-9
    assert gate.check(s, 3)[0].passed


def test_canonical_key_comes_from_config():
    """Under the canonical config the signer key is mac_key_hex, not the built-in demo key."""
    from laus_did.runner import Trial
    from laus_did.adversary import Adversary
    tr = Trial(CANON, 0, "t2", Adversary(CANON), None)
    assert tr.signer.key == bytes.fromhex(CANON.rev1.mac_key_hex)
    assert tr.signer.key != b"laus-m3-demo-key"

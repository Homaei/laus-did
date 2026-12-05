"""Externally persisted L5 audit chain.  StubPolicy, CPU only."""
from __future__ import annotations

import hashlib
from pathlib import Path

from laus_did.audit import run_nonce, verify_file
from laus_did.config import Config
from laus_did.policy import StubPolicy
from laus_did.runner import Trial, run_condition

FULL = dict(enable_l1=True, enable_l2=True, enable_l3=True, enable_l4=True, enable_l5=True)


def _run(tmp_path, seeds=(0, 1)):
    cfg = Config().with_defence(**FULL).with_rev1(audit="external_writer", audit_dir=str(tmp_path))
    return cfg, run_condition(cfg, "clean_full", "clean", list(seeds), policy=StubPolicy(cfg))


def test_intact_file_verifies(tmp_path):
    """An intact audit file verifies, has one line per slot, matches its SHA-256 and uses a per-run nonce."""
    cfg, res = _run(tmp_path)
    for r in res:
        p = Path(r.audit_path)
        assert r.audit_ok and p.exists()
        assert r.audit_file_sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
        assert len(p.read_bytes().splitlines()) == cfg.mission.horizon
        h0 = hashlib.sha256(bytes.fromhex(r.audit_nonce)).hexdigest()
        assert h0 != hashlib.sha256(b"laus-audit-genesis").hexdigest()


def _log_for(tmp_path, seed=0):
    """Re-run one seed with a Trial we keep, to get the in-process records."""
    from laus_did.audit import AuditWriter
    cfg = Config().with_defence(**FULL).with_rev1(audit="external_writer", audit_dir=str(tmp_path))
    from laus_did.adversary import Adversary
    tr = Trial(cfg, seed, "k", Adversary(cfg), None)
    w = AuditWriter()
    tr.audit_writer = w
    pol = StubPolicy(cfg)
    for _ in range(cfg.mission.horizon):
        p = tr.prepare()
        tr.finish(None if p is None else pol.decide_batch([p], [tr._pending["obs"]])[0])
    w.close()
    return tr


def test_truncated_altered_and_deleted_files_fail(tmp_path):
    """Verification fails for a truncated file, an altered digest and a deleted file."""
    tr = _log_for(tmp_path)
    path = tr.audit_path
    assert verify_file(path, tr.l5.log)[0] and tr.l5.verify_chain()
    data = path.read_bytes()
    path.write_bytes(data[:-5])                                  # truncated last line
    assert not verify_file(path, tr.l5.log)[0]
    lines = data.splitlines(keepends=True)
    slot, digest = lines[10].decode().strip().split(",")
    lines[10] = f"{slot},{'0' if digest[0] != '0' else '1'}{digest[1:]}\n".encode()
    path.write_bytes(b"".join(lines))                            # altered digest
    assert not verify_file(path, tr.l5.log)[0]
    path.unlink()                                                # deleted file
    assert verify_file(path, tr.l5.log) == (False, None)


def test_refuses_to_append_to_an_existing_file(tmp_path):
    """The writer raises FileExistsError rather than append to an existing audit file."""
    _run(tmp_path, seeds=(0,))
    import pytest
    with pytest.raises(FileExistsError):
        _run(tmp_path, seeds=(0,))


def test_nonces_differ_across_seeds_and_are_reproducible():
    """run_nonce is distinct across seeds and conditions, 32 characters long and deterministic."""
    a = [run_nonce("clean_full", s) for s in range(30)]
    assert len(set(a)) == 30 and all(len(x) == 32 for x in a)
    assert a == [run_nonce("clean_full", s) for s in range(30)]
    assert run_nonce("A2_full", 0) != run_nonce("clean_full", 0)

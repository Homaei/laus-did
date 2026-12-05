"""
Externally persisted L5 audit chain (rev1.audit = "external_writer").

    h_0 = sha256(nonce),  nonce = 32 bytes from a generator seeded by (condition, seed)
    h_t = sha256(h_{t-1} | payload_t)          (payload as in GovernanceLayer.append)

Digests are sent over a multiprocessing Queue to a separate writer process
(spawn context, so it never inherits a CUDA context) that appends "slot,hex\n"
to results/rev1/audit/<condition>/seed_<s>.log opened in "ab" mode, with flush
and fsync after every line.  At the end of a run the chain is recomputed from
the in-process records and compared line by line with the file.
"""
from __future__ import annotations

import hashlib
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np


def run_nonce(condition: str, seed: int) -> bytes:
    """32 bytes from a dedicated generator seeded by (condition, seed)."""
    h = hashlib.sha256(condition.encode()).digest()
    rng = np.random.default_rng([int.from_bytes(h[:8], "big"), int(seed)])
    return rng.bytes(32)


def audit_path(audit_dir: str, condition: str, seed: int) -> Path:
    return Path(audit_dir) / condition / f"seed_{seed}.log"


def _writer_main(queue) -> None:                 # runs in the child process
    files = {}
    try:
        while True:
            item = queue.get()
            if item is None:
                break
            path, line = item
            fh = files.get(path)
            if fh is None:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                fh = open(path, "ab")
                files[path] = fh
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    finally:
        for fh in files.values():
            fh.close()


class AuditWriter:
    """Owner of the writer process.  One per run_condition call."""

    def __init__(self):
        ctx = mp.get_context("spawn")
        self._q = ctx.Queue()
        self._p = ctx.Process(target=_writer_main, args=(self._q,), daemon=True)
        self._p.start()

    def send(self, path: Path, slot: int, digest: str) -> None:
        self._q.put((str(path), f"{int(slot)},{digest}\n".encode()))

    def close(self) -> None:
        self._q.put(None)
        self._p.join(timeout=120)
        if self._p.exitcode != 0:
            raise RuntimeError(f"audit writer exited with {self._p.exitcode}")


def verify_file(path: Path, log: list[dict]) -> tuple[bool, str | None]:
    """Compare the persisted file line by line with the in-process records.
    Returns (match, sha256 of the file or None if it is missing)."""
    path = Path(path)
    if not path.exists():
        return False, None
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines = lines[:-1]
    else:
        return False, sha                        # last line not terminated: truncated
    expected = [f"{int(r['slot'])},{r['chain']}".encode() for r in log]
    return lines == expected, sha


def quarantine_partial(path) -> Path | None:
    """
    Resume rule: a partially written audit file of an
    incomplete seed is renamed to <name>.partial (then .partial.1, .partial.2,
    ... if that exists) and the seed restarts from slot 0.  Never appended to,
    never deleted.  Returns the new path, or None if there was no file.
    """
    path = Path(path)
    if not path.exists():
        return None
    target = path.with_name(path.name + ".partial")
    i = 0
    while target.exists():
        i += 1
        target = path.with_name(f"{path.name}.partial.{i}")
    os.rename(path, target)
    return target


def quarantine_condition(audit_dir: str, condition: str, seeds) -> list[Path]:
    """Apply quarantine_partial to the audit files of the given (incomplete) seeds."""
    moved = []
    for s in seeds:
        p = quarantine_partial(audit_path(audit_dir, condition, s))
        if p is not None:
            moved.append(p)
    return moved

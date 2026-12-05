"""With record_separate, the defences read a DefenseRecord that prompt-memory poisoning cannot reach."""
from __future__ import annotations

import copy

import numpy as np

from laus_did.adversary import MemoryAdversary
from laus_did.config import Config
from laus_did.defenses import Calibration, CrossModalThresholds
from laus_did.observation import build_prompt
from laus_did.policy import StubPolicy
from laus_did.runner import Trial

FULL = dict(enable_l1=True, enable_l2=True, enable_l3=True, enable_l4=True, enable_l5=True)
CAL = Calibration(cross_modal=CrossModalThresholds(1.8767, 0.2517, 0.2714), beta=15 / 36)


def _same(a, b) -> bool:
    """Deep structural equality over arrays, dicts, sequences and plain objects."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.shape == b.shape \
            and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) or type(a).__name__ == "deque":
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, "__dict__") and not isinstance(a, type):
        return type(a) is type(b) and _same(vars(a), vars(b))
    return a == b


def _snapshot(record):
    d = {k: v for k, v in vars(record).items() if k != "cfg"}
    return copy.deepcopy(d)


def _walk(cfg):
    """Poison the memory with A_mem at every slot and count changes to the prompt and to the defence source."""
    tr = Trial(cfg, 0, "Amem", MemoryAdversary(cfg), CAL)
    pol = StubPolicy(cfg)
    checked = changed_prompt = changed_src = 0
    for t in range(cfg.mission.horizon):
        if len(tr.memory):
            before = _snapshot(tr.record)
            src_before = copy.deepcopy([vars(r) for r in tr.dsrc.records])
            prompt_before = build_prompt(_dummy_obs(tr), tr.memory, cfg)
            tr.adversary.poison_memory(tr.memory, t)          # the injection
            assert _same(before, _snapshot(tr.record)), f"DefenseRecord changed at slot {t}"
            checked += 1
            changed_prompt += build_prompt(_dummy_obs(tr), tr.memory, cfg) != prompt_before
            changed_src += not _same(src_before, [vars(r) for r in tr.dsrc.records])
        p = tr.prepare()
        tr.finish(None if p is None else pol.decide_batch([p], [tr._pending["obs"]])[0])
    return checked, changed_prompt, changed_src


def _dummy_obs(tr):
    from laus_did.observation import Observation
    f = tr.env.reported_features()
    return Observation(slot=tr.env.t, queue=f["q"], energy=f["e"], path_loss=f["l"],
                       sensor_xy=tr.env.state.sensor_xy, uav_xy=tr.env.state.uav_xy)


def test_amem_cannot_reach_the_defense_record():
    """A_mem changes the prompt but never the DefenseRecord or the records the defences read."""
    cfg = Config().with_defence(**FULL).with_rev1(record_separate=True)
    checked, changed_prompt, changed_src = _walk(cfg)
    assert checked == cfg.mission.horizon - 1
    assert changed_prompt > 0          # the injection still alters what the agent reads
    assert changed_src == 0            # ...and never what the defences read


def test_legacy_defences_read_the_poisoned_memory():
    """With record_separate=false (tvt-v1 default) the defences read the poisoned prompt memory."""
    cfg = Config().with_defence(**FULL)
    _, changed_prompt, changed_src = _walk(cfg)
    assert changed_prompt > 0 and changed_src > 0

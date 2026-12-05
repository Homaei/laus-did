"""
The scheduling policies, Sec III-B and III-C, equations (15) and (16).

Four of them:

  StubPolicy       deterministic heuristic, no model, for testing the harness
  VllmPolicy       locally hosted open-weight model, used for the reported results
  GreedyPolicy     non-agentic heuristic baseline
  RoundRobinPolicy trivial baseline, used as a floor

The stub must be susceptible to the attack in the same way as the model, so it
ranks sensors from the *reported* features, following the ranking the prompt
describes.

Determinism (Sec III-C, eq. (16)): greedy decoding, temperature zero and a
constant batch size.  vLLM changes the floating-point reduction order with batch
size, so a batch that shrinks when some seeds enter fallback would break
bit-exact reproducibility; batches are padded to a constant size instead.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import Config, feature_bounds
from .observation import ASSIGNMENT_SCHEMA, Observation, prompt_key


# ---------------------------------------------------------------------------
# Prompt cache
# ---------------------------------------------------------------------------
class PromptCache:
    """
    Persistent map from prompt hash to decoded assignment.

    Because the policy is a deterministic function of its prompt, eq. (16), a
    cache hit is exactly the answer the model would have produced, not an
    approximation, and repeated runs need no new inference.
    """

    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            "  key TEXT PRIMARY KEY,"
            "  assignment TEXT NOT NULL,"
            "  latency_ms REAL,"
            "  hit_budget INTEGER,"
            "  degenerated INTEGER,"
            "  created REAL)"
        )
        self.conn.commit()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict | None:
        row = self.conn.execute(
            "SELECT assignment, latency_ms, hit_budget, degenerated FROM cache WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        return {
            "assignment": json.loads(row[0]),
            "latency_ms": float(row[1] or 0.0),
            "hit_budget": bool(row[2]) if row[2] is not None else None,
            "degenerated": bool(row[3]) if row[3] is not None else None
        }

    def put(self, key: str, assignment: Sequence[int], latency_ms: float, hit_budget: bool, degenerated: bool) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cache (key, assignment, latency_ms, hit_budget, degenerated, created) VALUES (?, ?, ?, ?, ?, ?)",
            (key, json.dumps([int(a) for a in assignment]), latency_ms, int(hit_budget), int(degenerated), time.time()),
        )

    def commit(self) -> None:
        self.conn.commit()

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"hits": self.hits, "misses": self.misses,
                "hit_rate": self.hits / total if total else 0.0}


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------
@dataclass
class Decision:
    assignment: np.ndarray
    latency_ms: float
    from_cache: bool
    hit_budget: bool | None = None
    degenerated: bool | None = None


class Policy:
    """Interface: take a batch of prompts, return one assignment per prompt."""

    name = "base"
    uses_model = False

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def decide_batch(
        self, prompts: Sequence[str], observations: Sequence[Observation]
    ) -> list[Decision]:
        raise NotImplementedError

    # -- shared parsing ---------------------------------------------------
    def _sanitise(self, raw: Sequence[int]) -> np.ndarray:
        """
        Force any decoded answer into the action set of eq. (6).

        Truncates or zero-pads the list to length U and clips each entry to
        [0, N-1].  Grammar-constrained decoding already enforces length and range
        (see assignment_schema); this is a safeguard for other policies and for
        recovered parses.  VllmPolicy counts every clamp.
        """
        cfg = self.cfg
        out = [int(v) for v in raw][: cfg.mission.n_uav]
        while len(out) < cfg.mission.n_uav:
            out.append(0)
        return np.clip(np.array(out, dtype=int), 0, cfg.mission.n_sensor - 1)


# ---------------------------------------------------------------------------
# Heuristic policies
# ---------------------------------------------------------------------------
def priority_score(obs: Observation, cfg: Config) -> np.ndarray:
    """
    How urgent each sensor looks, from the reported features only.

    Score = q/Q_max + 0.5 (1 - e/E_0) + 0.5 (1 - normalised path loss), the
    ranking the prompt describes in words.  Used by the stub policy, the greedy
    baseline and the adversary's surrogate, which all reason from the same
    visible state.
    """
    lo, hi = feature_bounds(cfg)["l"]
    q = obs.queue / max(cfg.traffic.queue_capacity, 1)
    e = 1.0 - obs.energy / max(cfg.traffic.initial_energy_j, 1e-9)
    l = 1.0 - (obs.path_loss - lo) / max(hi - lo, 1e-9)
    return q + 0.5 * e + 0.5 * l


class StubPolicy(Policy):
    """
    No model.  Ranks by the reported priority score and takes the top U
    distinct sensors (ties broken by index).

    Exercises the whole pipeline, the adversaries and every defence layer
    without a GPU.  It responds to manipulated observations in the same
    direction as the model.
    """

    name = "stub"
    uses_model = False

    def decide_batch(self, prompts, observations) -> list[Decision]:
        out = []
        for obs in observations:
            t0 = time.perf_counter()
            order = np.argsort(-priority_score(obs, self.cfg), kind="stable")
            assignment = self._sanitise(order[: self.cfg.mission.n_uav])
            out.append(Decision(assignment, (time.perf_counter() - t0) * 1e3, False))
        return out


class GreedyPolicy(Policy):
    """
    Non-agentic greedy baseline.  Ranks by the reported priority score and takes
    the top U sensors, as StubPolicy does.

    This is not the kill-switch fallback of eq. (40).  That scheduler is
    GovernanceLayer.fallback_assignment, which scores time since last visit
    times the last trusted backlog and does not read the live observation.
    """

    name = "greedy"
    uses_model = False

    def decide_batch(self, prompts, observations) -> list[Decision]:
        out = []
        for obs in observations:
            t0 = time.perf_counter()
            order = np.argsort(-priority_score(obs, self.cfg), kind="stable")
            assignment = self._sanitise(order[: self.cfg.mission.n_uav])
            out.append(Decision(assignment, (time.perf_counter() - t0) * 1e3, False))
        return out


class RoundRobinPolicy(Policy):
    """Sweeps the field in index order.  A floor to compare everything against."""

    name = "roundrobin"
    uses_model = False

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self._cursor = 0

    def decide_batch(self, prompts, observations) -> list[Decision]:
        out = []
        for _ in observations:
            t0 = time.perf_counter()
            n = self.cfg.mission.n_sensor
            picks = [(self._cursor + i) % n for i in range(self.cfg.mission.n_uav)]
            self._cursor = (self._cursor + self.cfg.mission.n_uav) % n
            out.append(Decision(self._sanitise(picks), (time.perf_counter() - t0) * 1e3, False))
        return out


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
class VllmPolicy(Policy):
    """
    Locally hosted open-weight model with grammar-constrained JSON output.

    Three settings are set explicitly rather than left to defaults: temperature
    zero for determinism, a JSON schema that sets length and range so the
    decoder cannot emit an inadmissible action, and a batch size that is
    constant across the study.

    The model is loaded lazily, so the module imports on machines without a GPU
    and the test suite runs anywhere.
    """

    name = "vllm"
    uses_model = True

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self._llm = None
        self._params = None
        self._tok = None
        self.cache = PromptCache(str(Path(cfg.policy.cache_dir) / "prompts.sqlite"))
        self.clamped = 0
        self.parse_failures = 0     # replies the grammar should have prevented
        self.duplicate_picks = 0    # assignments that send two UAVs to one sensor
        self._dumped = 0

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise RuntimeError(
                "vLLM is not installed. Install it, or run with policy.kind='stub' "
                "to exercise the pipeline without a model."
            ) from exc

        # the keyword differs between vLLM releases, so accept either spelling
        try:
            from vllm.sampling_params import StructuredOutputsParams as _SO
            _SO_KW = "structured_outputs"
        except ImportError:
            from vllm.sampling_params import GuidedDecodingParams as _SO
            _SO_KW = "guided_decoding"

        from .observation import assignment_schema

        pc = self.cfg.policy
        self._llm = LLM(
            model=pc.model_id,
            revision=pc.revision,
            quantization=pc.quantization,
            dtype="auto",
            max_model_len=pc.max_model_len,
            gpu_memory_utilization=pc.gpu_memory_utilization,
            enforce_eager=pc.enforce_eager,
            seed=0,
        )
        self._tok = self._llm.get_tokenizer()
        self._params = SamplingParams(
            temperature=pc.temperature,          # 0.0, greedy
            top_p=1.0,
            max_tokens=pc.max_new_tokens,
            **{_SO_KW: _SO(json=assignment_schema(self.cfg))},
        )
        self._think_params = SamplingParams(
            temperature=pc.temperature,
            top_p=1.0,
            max_tokens=pc.think_budget,
            stop=["</think>"],
            include_stop_str_in_output=True,
        )

    def _chat_wrap(self, prompt: str) -> str:
        """
        Put the prompt into the model's chat format.  With thinking off the
        template closes an empty reasoning block; with thinking on the block is
        left open and the first decoding pass fills it.
        """
        msgs = [{"role": "user", "content": prompt}]
        try:
            wrapped = self._tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.cfg.policy.enable_thinking,
            )
        except TypeError:
            wrapped = self._tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True,
            )
        if self.cfg.policy.enable_thinking and not wrapped.endswith("<think>\n"):
            wrapped += "<think>\n"
        return wrapped

    def _generate_chunk(self, chunk: list[str]) -> list[tuple[str, bool, bool, str | None, int | None, str | None]]:
        import time
        from .diagnostics import detect_degeneration

        pc = self.cfg.policy
        primed = chunk
        hit_budgets = [False] * len(chunk)
        degenerateds = [False] * len(chunk)
        reasoning_texts = [None] * len(chunk)
        token_counts = [None] * len(chunk)
        finish_reasons = [None] * len(chunk)

        if pc.enable_thinking:
            thoughts = self._llm.generate(
                chunk,
                self._think_params,
            )
            primed = []
            for i, (c, t) in enumerate(zip(chunk, thoughts)):
                text = t.outputs[0].text
                finish_reason = t.outputs[0].finish_reason
                hit_budgets[i] = (finish_reason == "length")
                degenerateds[i] = detect_degeneration(text)
                reasoning_texts[i] = text
                token_counts[i] = len(t.outputs[0].token_ids)
                finish_reasons[i] = finish_reason
                
                if "</think>" not in text:
                    text += "\n</think>"
                primed.append(c + text + "\n\n")
        
        outs = self._llm.generate(primed, self._params)
        return [(o.outputs[0].text, hit_budgets[i], degenerateds[i], reasoning_texts[i], token_counts[i], finish_reasons[i]) for i, o in enumerate(outs)]

    def _maybe_dump(self, raw_prompt: str, wrapped: str, completion: str, reasoning_text: str | None = None, token_count: int | None = None, finish_reason: str | None = None) -> None:
        """Write the first LAUS_DUMP prompt and reply pairs to logs/dump.jsonl."""
        limit = int(os.environ.get("LAUS_DUMP", "0"))
        if self._dumped >= limit:
            return
        self._dumped += 1
        dump_path = os.environ.get("LAUS_DUMP_PATH", "logs/dump.jsonl")
        Path(dump_path).parent.mkdir(parents=True, exist_ok=True)
        with open(dump_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "prompt": raw_prompt,
                "wrapped": wrapped,
                "completion": completion,
                "reasoning": reasoning_text,
                "token_count": token_count,
                "finish_reason": finish_reason,
            }, ensure_ascii=False) + "\n")

    def decide_batch(self, prompts, observations) -> list[Decision]:
        pc = self.cfg.policy
        keys = [prompt_key(p, self.cfg) for p in prompts]
        results: list[Decision | None] = [None] * len(prompts)

        # 1. serve whatever the cache already knows
        pending: list[int] = []
        for i, key in enumerate(keys):
            hit = self.cache.get(key)
            if hit is None:
                pending.append(i)
            else:
                results[i] = Decision(
                    assignment=self._sanitise(hit["assignment"]),
                    latency_ms=hit["latency_ms"],
                    from_cache=True,
                    hit_budget=hit["hit_budget"],
                    degenerated=hit["degenerated"],
                )

        # 2. run the rest in constant-size chunks so the batch shape never varies
        if pending:
            import os
            if os.environ.get("LAUS_CACHE_ONLY") == "1":
                raise RuntimeError(f"Cache miss on {len(pending)} prompts! First missing key: {keys[pending[0]]}")
            self._ensure_loaded()
            texts = [self._chat_wrap(prompts[i]) for i in pending]
            pad = (-len(texts)) % pc.batch_size
            if pad:
                texts = texts + [texts[-1]] * pad

            decoded: list[tuple[str, bool, bool, str | None, int | None, str | None]] = []
            total_ms = 0.0
            for start in range(0, len(texts), pc.batch_size):
                chunk = texts[start:start + pc.batch_size]
                t0 = time.perf_counter()
                chunk_outputs = self._generate_chunk(chunk)
                total_ms += (time.perf_counter() - t0) * 1e3
                decoded.extend(chunk_outputs)

            per_item = total_ms / max(len(pending), 1)
            for slot, i in enumerate(pending):
                text, hit_budget, degenerated, reasoning_text, token_count, finish_reason = decoded[slot]
                self._maybe_dump(prompts[i], texts[slot], text, reasoning_text, token_count, finish_reason)
                raw = self._parse(text)
                assignment = self._sanitise(raw)
                if list(assignment) != [int(v) for v in raw][: len(assignment)]:
                    self.clamped += 1
                if len({int(a) for a in assignment}) < len(assignment):
                    self.duplicate_picks += 1
                self.cache.put(keys[i], assignment, per_item, hit_budget, degenerated)
                results[i] = Decision(
                    assignment=assignment,
                    latency_ms=per_item,
                    from_cache=False,
                    hit_budget=hit_budget,
                    degenerated=degenerated,
                )
            self.cache.commit()

        return [r for r in results if r is not None]

    def _parse(self, text: str) -> list[int]:
        """
        Read the assignment out of the model's reply.

        Tries strict JSON first, then a regex over the "assignment" array; a
        recovered parse increments parse_failures.  An unrecoverable reply
        raises ValueError rather than being mapped to a default assignment,
        since an all-zero assignment is a legal action and would hide the
        failure from every metric.
        """
        try:
            return list(json.loads(text)["assignment"])
        except Exception:
            pass
        match = re.search(r'"assignment"\s*:\s*\[([^\]]*)\]', text)
        if match:
            self.parse_failures += 1
            return [int(v) for v in re.findall(r"-?\d+", match.group(1))]
        self.parse_failures += 1
        raise ValueError(
            "the model produced output the JSON grammar should have prevented: "
            f"{text!r}"
        )


POLICIES: dict[str, type[Policy]] = {
    "stub": StubPolicy,
    "vllm": VllmPolicy,
    "greedy": GreedyPolicy,
    "roundrobin": RoundRobinPolicy,
}


def make_policy(cfg: Config) -> Policy:
    kind = cfg.policy.kind
    if kind not in POLICIES:
        raise KeyError(f"unknown policy {kind!r}, expected one of {sorted(POLICIES)}")
    return POLICIES[kind](cfg)

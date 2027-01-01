"""Episode traces: the raw material for error analysis.

Traces are JSONL, one episode per line, written as the run proceeds rather than
at the end -- a sweep that dies at episode 700 should still leave 699 readable
traces behind.

Each record carries the **harness configuration** that produced it, not just the
result. Harness choices (turn caps, tool-round caps, effort level, prompt
revision) materially change agent performance, so a score reported without them
is not reproducible and not comparable across iterations.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from flywheel.config import Settings
from flywheel.eval.graders import EpisodeGrade
from flywheel.sim.conversation import Transcript
from flywheel.world.db import WorldState


class HarnessConfig(BaseModel):
    """Everything about the rig that could move the score.

    Recorded per episode so two runs can be compared honestly, and so a reader
    can tell whether a change came from the agent or from the scaffolding.
    """

    agent_model: str
    agent_effort: str
    user_sim_model: str
    user_sim_temperature: float
    max_turns: int
    max_tool_rounds: int
    policy_sha: str
    prompt_sha: str
    #: Always false for a measurement sweep. A cached response is not an
    #: independent trial, so pass^k over cached episodes is meaningless.
    cache_enabled: bool

    model_config = {"frozen": True}


class EpisodeTrace(BaseModel):
    """One episode, start to finish."""

    scenario_id: str
    trial: int
    split: str
    tags: list[str] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)
    outcome_kind: str = ""

    grade: EpisodeGrade
    transcript: Transcript
    expected_state: WorldState
    actual_state: WorldState
    harness: HarnessConfig

    started_at: str = ""
    finished_at: str = ""
    #: Free-text annotation added during open coding. Empty until a human reads it.
    annotation: str = ""
    #: Taxonomy label assigned during axial coding.
    failure_category: str = ""

    def summary_line(self) -> str:
        verdict = "PASS" if self.grade.passed else "FAIL"
        return (
            f"{verdict} {self.scenario_id}#{self.trial} "
            f"turns={self.grade.turn_count} tools={self.grade.tool_call_count} "
            f"${self.grade.cost_usd:.4f} "
            f"{self.grade.first_failure or ''}"
        ).strip()


class TraceWriter:
    """Append-only JSONL writer, flushed per record."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")

    def write(self, trace: EpisodeTrace) -> None:
        self._handle.write(trace.model_dump_json() + "\n")
        self._handle.flush()  # survive a mid-sweep crash

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> TraceWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def read_traces(path: Path) -> Iterator[EpisodeTrace]:
    """Stream traces back. Skips blank lines; raises on malformed ones."""
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield EpisodeTrace.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno} is not a valid trace: {exc}") from exc


def write_traces(path: Path, traces: list[EpisodeTrace]) -> None:
    """Rewrite a trace file wholesale -- used after annotation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(trace.model_dump_json() + "\n")


def sha8(text: str) -> str:
    """Short content hash, for pinning the policy and prompt revisions."""
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def build_harness_config(
    settings: Settings, *, policy: str, system_prompt: str, max_tool_rounds: int
) -> HarnessConfig:
    return HarnessConfig(
        agent_model=settings.agent_model,
        agent_effort=settings.agent_effort,
        user_sim_model=settings.user_sim_model,
        user_sim_temperature=settings.user_sim_temperature,
        max_turns=settings.max_turns,
        max_tool_rounds=max_tool_rounds,
        policy_sha=sha8(policy),
        prompt_sha=sha8(system_prompt),
        cache_enabled=settings.llm_cache_enabled,
    )


def utc_stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def default_trace_path(runs_dir: Path, label: str) -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    return runs_dir / f"{stamp}-{label}.jsonl"

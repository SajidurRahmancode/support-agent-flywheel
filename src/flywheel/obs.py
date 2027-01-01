"""Observability: logging, episode context, and cost attribution.

Three things live here because they are one concern -- knowing what the harness
did, where, and what it cost.

**Episode context.** A log line emitted deep inside a tool guard is useless
without knowing which episode produced it. Rather than threading an identifier
through every signature, the runner sets a :class:`contextvars.ContextVar` per
episode and the log formatter reads it. ``contextvars`` rather than a global
because episodes run concurrently under asyncio, and a plain global would
interleave identifiers across tasks.

**Cost attribution.** ``CostTracker`` only ever knew a running total, which
answers "have I spent too much" but not "on what". The ledger records every
call against its model, role, scenario and trial, so a sweep can be broken down
afterwards -- the customer simulator turning out to cost more than the agent is
the kind of thing you want to discover from a table, not from a surprise bill.
"""

from __future__ import annotations

import json
import logging
import sys
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

# --- Episode context -------------------------------------------------------

#: (scenario_id, trial). Empty when no episode is in flight.
_episode: ContextVar[tuple[str, int] | None] = ContextVar("flywheel_episode", default=None)

#: Which component is making a model call: agent, customer, judge.
_role: ContextVar[str] = ContextVar("flywheel_role", default="-")


def current_episode() -> tuple[str, int] | None:
    return _episode.get()


def current_role() -> str:
    return _role.get()


def episode_label() -> str:
    ep = _episode.get()
    return f"{ep[0]}#{ep[1]}" if ep else "-"


@contextmanager
def episode_context(scenario_id: str, trial: int) -> Iterator[None]:
    """Tag every log line and cost entry emitted inside with this episode."""
    token = _episode.set((scenario_id, trial))
    try:
        yield
    finally:
        _episode.reset(token)


@contextmanager
def role_context(role: str) -> Iterator[None]:
    """Tag calls made inside as coming from ``role``."""
    token = _role.set(role)
    try:
        yield
    finally:
        _role.reset(token)


# --- Logging ---------------------------------------------------------------

#: Roles, for grouping in the cost report.
ROLE_AGENT = "agent"
ROLE_CUSTOMER = "customer"
ROLE_JUDGE = "judge"


class EpisodeFilter(logging.Filter):
    """Attach the current episode and role to every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.episode = episode_label()
        record.role = current_role()
        # Trim `flywheel.eval.runner` to `runner` so the column stays narrow.
        record.short = record.name.rsplit(".", 1)[-1]
        return True


class ConsoleFormatter(logging.Formatter):
    """Compact, aligned, readable while a sweep scrolls past."""

    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, "%H:%M:%S")
        ep = getattr(record, "episode", "-")
        short = getattr(record, "short", record.name)
        head = f"{ts} {record.levelname:<5} {short:<12} {ep:<34}"
        text = record.getMessage()
        if record.exc_info:
            text += "\n" + self.formatException(record.exc_info)
        return f"{head} {text}"


class JsonlFormatter(logging.Formatter):
    """One JSON object per line, for grepping and post-hoc analysis."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "episode": getattr(record, "episode", None),
            "role": getattr(record, "role", None),
            "msg": record.getMessage(),
        }
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(
    level: str = "INFO",
    *,
    jsonl_path: Path | None = None,
    quiet_libraries: bool = True,
) -> None:
    """Configure root logging. Safe to call more than once.

    ``jsonl_path`` adds a machine-readable sidecar alongside the console output,
    which is what makes a failed sweep debuggable after the fact.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    root.setLevel(logging.DEBUG)  # handlers do the filtering
    episode_filter = EpisodeFilter()

    console = logging.StreamHandler(sys.stderr)
    console.setLevel(getattr(logging, level.upper(), logging.INFO))
    console.setFormatter(ConsoleFormatter())
    console.addFilter(episode_filter)
    root.addHandler(console)

    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        sidecar = logging.FileHandler(jsonl_path, encoding="utf-8")
        sidecar.setLevel(logging.DEBUG)  # always verbose on disk
        sidecar.setFormatter(JsonlFormatter())
        sidecar.addFilter(episode_filter)
        root.addHandler(sidecar)

    if quiet_libraries:
        # httpx logs every request at INFO, which buries 900 episodes of output.
        for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "openai", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def log_extra(**fields: object) -> dict[str, object]:
    """Build the ``extra=`` payload the JSONL formatter picks up."""
    return {"extra_fields": fields}


# --- Cost ledger -----------------------------------------------------------


@dataclass(frozen=True)
class CostEntry:
    """One model call, attributed."""

    model: str
    role: str
    scenario_id: str
    trial: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    cached: bool
    latency_s: float


@dataclass
class CostLedger:
    """Every model call in a run, aggregatable by any dimension."""

    entries: list[CostEntry] = field(default_factory=list)

    def record(self, entry: CostEntry) -> None:
        self.entries.append(entry)

    # --- aggregates --------------------------------------------------------

    @property
    def total_usd(self) -> float:
        return sum(e.cost_usd for e in self.entries if not e.cached)

    @property
    def call_count(self) -> int:
        return len(self.entries)

    @property
    def cached_count(self) -> int:
        return sum(1 for e in self.entries if e.cached)

    def group(self, key: str) -> dict[str, dict[str, float]]:
        """Aggregate by one attribute of :class:`CostEntry`."""
        out: dict[str, dict[str, float]] = defaultdict(
            lambda: {"calls": 0.0, "cost_usd": 0.0, "in": 0.0, "out": 0.0, "latency_s": 0.0}
        )
        for e in self.entries:
            bucket = out[str(getattr(e, key))]
            bucket["calls"] += 1
            bucket["in"] += e.prompt_tokens
            bucket["out"] += e.completion_tokens
            bucket["latency_s"] += e.latency_s
            if not e.cached:
                bucket["cost_usd"] += e.cost_usd
        return dict(out)

    def most_expensive_scenarios(self, limit: int = 10) -> list[tuple[str, float, int]]:
        per = self.group("scenario_id")
        rows = [(k, v["cost_usd"], int(v["calls"])) for k, v in per.items()]
        rows.sort(key=lambda r: -r[1])
        return rows[:limit]

    def report(self, limit: int = 8) -> str:
        """The breakdown printed at the end of a sweep."""
        if not self.entries:
            return "No model calls recorded."

        lines = [
            f"Cost: ${self.total_usd:.4f} across {self.call_count} calls "
            f"({self.cached_count} served from cache)",
        ]

        for dimension, heading in (("role", "By component"), ("model", "By model")):
            groups = self.group(dimension)
            lines.append(f"\n  {heading}:")
            lines.append(
                f"    {'':<34} {'calls':>6} {'in tok':>10} {'out tok':>9} "
                f"{'cost':>10} {'share':>7}"
            )
            for name, v in sorted(groups.items(), key=lambda kv: -kv[1]["cost_usd"]):
                share = v["cost_usd"] / self.total_usd if self.total_usd else 0.0
                lines.append(
                    f"    {name:<34} {int(v['calls']):>6} {int(v['in']):>10,} "
                    f"{int(v['out']):>9,} ${v['cost_usd']:>9.4f} {share:>6.1%}"
                )

        pricey = self.most_expensive_scenarios(limit)
        if len(pricey) > 1:
            lines.append(f"\n  Most expensive scenarios (top {len(pricey)}):")
            for sid, cost, calls in pricey:
                lines.append(f"    {sid:<50} ${cost:>8.4f}  {calls:>4} calls")

        return "\n".join(lines)

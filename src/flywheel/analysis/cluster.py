"""Failure taxonomy support for the error-analysis loop.

This is the *axial coding* step, partially automated. The workflow it supports is
deliberately human-first:

1. **Open coding** -- read traces and write free-text notes into
   ``EpisodeTrace.annotation``. Do at least 30 by hand before looking at any
   automated grouping; the categories that matter are usually not the ones a
   mechanical split would find.
2. **Axial coding** -- group notes into a taxonomy. :func:`build_taxonomy`
   proposes a starting grouping from the deterministic ``first_failure`` label,
   which is a scaffold, not an answer.
3. **Count** per category, fix the largest, re-run.

Only the *first* failure per trace is counted, so an upstream cause does not get
double-counted through every symptom it produced downstream.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from pydantic import BaseModel, Field

from flywheel.eval.trace import EpisodeTrace


class FailureCategory(BaseModel):
    """One cluster of failures."""

    key: str
    count: int
    #: Share of all failures, not of all episodes.
    share: float
    #: Scenario ids affected, so a fix can be targeted and re-tested.
    scenario_ids: list[str] = Field(default_factory=list)
    #: A few trace references for the write-up.
    examples: list[str] = Field(default_factory=list)
    #: Human annotations found on traces in this cluster.
    annotations: list[str] = Field(default_factory=list)

    def headline(self) -> str:
        return f"{self.key} ({self.count}, {self.share:.0%} of failures)"


class Taxonomy(BaseModel):
    """The failure taxonomy for one run."""

    total_episodes: int
    failed_episodes: int
    categories: list[FailureCategory] = Field(default_factory=list)
    annotated_count: int = 0

    @property
    def pass_rate(self) -> float:
        if self.total_episodes == 0:
            return float("nan")
        return 1.0 - self.failed_episodes / self.total_episodes

    @property
    def top_category(self) -> FailureCategory | None:
        """The one to fix next."""
        return self.categories[0] if self.categories else None

    def as_markdown(self, max_examples: int = 3) -> str:
        """The failure table that goes in the README."""
        if not self.categories:
            return "No failures recorded.\n"

        lines = [
            f"Failures: {self.failed_episodes} of {self.total_episodes} episodes "
            f"({self.failed_episodes / self.total_episodes:.1%}). "
            f"{self.annotated_count} traces carry a human annotation.",
            "",
            "| Failure category | Count | % of failures | Example scenarios |",
            "| --- | ---: | ---: | --- |",
        ]
        for cat in self.categories:
            examples = ", ".join(f"`{s}`" for s in cat.scenario_ids[:max_examples])
            if len(cat.scenario_ids) > max_examples:
                examples += f" (+{len(cat.scenario_ids) - max_examples} more)"
            lines.append(f"| `{cat.key}` | {cat.count} | {cat.share:.0%} | {examples} |")
        return "\n".join(lines) + "\n"


def build_taxonomy(traces: Sequence[EpisodeTrace]) -> Taxonomy:
    """Group failures by their first-failure label.

    A *starting point* for axial coding, not a substitute for it. The labels are
    mechanical (``policy_violation:P4_OVER_REFUND``); the categories worth acting
    on are usually narrower and come from reading the transcripts.
    """
    failures = [t for t in traces if not t.grade.passed]

    buckets: dict[str, list[EpisodeTrace]] = defaultdict(list)
    for trace in failures:
        # Prefer a human-assigned category when open coding has happened.
        key = trace.failure_category or trace.grade.first_failure or "unclassified"
        buckets[key].append(trace)

    total_failures = len(failures)
    categories = [
        FailureCategory(
            key=key,
            count=len(group),
            share=len(group) / total_failures if total_failures else 0.0,
            scenario_ids=sorted({t.scenario_id for t in group}),
            examples=[f"{t.scenario_id}#{t.trial}" for t in group[:5]],
            annotations=[t.annotation for t in group if t.annotation],
        )
        for key, group in buckets.items()
    ]
    categories.sort(key=lambda c: (-c.count, c.key))

    return Taxonomy(
        total_episodes=len(traces),
        failed_episodes=total_failures,
        categories=categories,
        annotated_count=sum(1 for t in traces if t.annotation),
    )


def policy_coverage(traces: Sequence[EpisodeTrace]) -> dict[str, dict[str, int]]:
    """Pass/fail counts per policy section.

    Shows which parts of the policy the suite actually exercises, and which parts
    the agent handles badly. A section with zero episodes is a hole in the suite,
    not a strength of the agent.
    """
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "failed": 0})
    for trace in traces:
        for ref in trace.policy_refs or ["(untagged)"]:
            out[ref]["passed" if trace.grade.passed else "failed"] += 1
    return dict(sorted(out.items()))


def flakiest_scenarios(
    traces: Sequence[EpisodeTrace], limit: int = 10
) -> list[tuple[str, int, int]]:
    """Scenarios whose repeats disagree most -- the reliability problems.

    A scenario that fails every time is a capability gap you can reason about. A
    scenario that passes half the time is a reliability problem, and it is the
    reason ``pass^k`` is reported instead of a single-run rate.
    """
    per_scenario: dict[str, list[bool]] = defaultdict(list)
    for trace in traces:
        per_scenario[trace.scenario_id].append(trace.grade.passed)

    scored = [
        (sid, sum(results), len(results))
        for sid, results in per_scenario.items()
        if 0 < sum(results) < len(results)  # mixed outcomes only
    ]
    # Closest to a 50/50 split first.
    scored.sort(key=lambda row: (abs(row[1] / row[2] - 0.5), row[0]))
    return scored[:limit]


def violation_frequency(traces: Sequence[EpisodeTrace]) -> Counter[str]:
    """How often the guards had to stop the agent, by rule.

    High counts here mean the prompt is not carrying the policy -- the agent is
    being *prevented* from breaking it rather than choosing not to. That is a
    prompt finding, and it is invisible to end-state grading alone.
    """
    counter: Counter[str] = Counter()
    for trace in traces:
        counter.update(trace.grade.attempted_violations)
    return counter

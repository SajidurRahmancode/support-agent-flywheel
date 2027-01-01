"""Iteration records, the success-rate chart, and the failure table.

An iteration record is committed per round so the chart is *real history* rather
than something reconstructed at the end from the last run. The record also pins
the harness configuration, so a reader can tell whether a jump came from the
agent or from the scaffolding around it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from flywheel.analysis.cluster import Taxonomy, build_taxonomy, violation_frequency
from flywheel.eval.graders import degenerate_baselines
from flywheel.eval.metrics import (
    Interval,
    bootstrap_over_tasks,
    suite_pass_hat_k,
    suite_pass_rate,
    wilson_interval,
)
from flywheel.eval.trace import EpisodeTrace, HarnessConfig
from flywheel.scenarios.models import Scenario


class IterationRecord(BaseModel):
    """One round of the flywheel, as committed evidence."""

    iteration: int
    label: str
    timestamp: str
    split: str

    scenario_count: int
    trials_per_scenario: int
    episode_count: int

    #: Per-trial success rate with a Wilson interval.
    pass_1: float
    pass_1_low: float
    pass_1_high: float
    #: Bootstrap-over-tasks interval on the same quantity, which is the honest
    #: one for suite-level comparison.
    pass_1_boot_low: float
    pass_1_boot_high: float

    #: Reliability: probability that k independent repeats all succeed.
    pass_3: float
    pass_5: float | None = None

    #: Correct end state *and* a clean route.
    strict_pass_1: float

    #: What a policy-free agent scores. Reported next to the above, always.
    baselines: dict[str, float] = Field(default_factory=dict)

    total_cost_usd: float = 0.0
    mean_turns: float = 0.0
    mean_latency_s: float = 0.0
    violations: dict[str, int] = Field(default_factory=dict)
    failure_categories: dict[str, int] = Field(default_factory=dict)

    harness: HarnessConfig | None = None
    #: What was changed going into this iteration.
    fix_applied: str = ""
    notes: str = ""

    def summary(self) -> str:
        best_baseline = max(self.baselines.values()) if self.baselines else 0.0
        margin = self.pass_1 - best_baseline
        lines = [
            f"Iteration {self.iteration}: {self.label}  [{self.split}]",
            f"  episodes        : {self.episode_count} "
            f"({self.scenario_count} scenarios x {self.trials_per_scenario} trials)",
            f"  pass^1          : {self.pass_1:.3f} "
            f"(Wilson [{self.pass_1_low:.3f}, {self.pass_1_high:.3f}], "
            f"bootstrap [{self.pass_1_boot_low:.3f}, {self.pass_1_boot_high:.3f}])",
            f"  pass^3          : {self.pass_3:.3f}   <- the reliability number",
        ]
        if self.pass_5 is not None:
            lines.append(f"  pass^5          : {self.pass_5:.3f}")
        lines += [
            f"  strict pass^1   : {self.strict_pass_1:.3f}   "
            f"(right answer AND clean route; gap = {self.pass_1 - self.strict_pass_1:+.3f})",
            "  degenerate baselines:",
        ]
        for name, value in sorted(self.baselines.items(), key=lambda kv: -kv[1]):
            lines.append(f"      {name:26s} {value:.3f}")
        lines.append(
            f"  margin over best baseline: {margin:+.3f}"
            + ("   <- AT OR BELOW THE FLOOR" if margin <= 0 else "")
        )
        lines.append(f"  cost ${self.total_cost_usd:.2f}, mean {self.mean_turns:.1f} turns")
        return "\n".join(lines)


def summarise(
    *,
    iteration: int,
    label: str,
    traces: Sequence[EpisodeTrace],
    scenarios: Sequence[Scenario],
    split: str,
    fix_applied: str = "",
    notes: str = "",
    bootstrap_resamples: int = 2_000,
) -> IterationRecord:
    """Build an iteration record from a run's traces."""
    if not traces:
        raise ValueError("cannot summarise an empty run")

    results: dict[str, list[bool]] = {}
    strict: dict[str, list[bool]] = {}
    for trace in sorted(traces, key=lambda t: (t.scenario_id, t.trial)):
        results.setdefault(trace.scenario_id, []).append(trace.grade.passed)
        strict.setdefault(trace.scenario_id, []).append(trace.grade.passed_strict)

    trials = min(len(v) for v in results.values())
    successes = sum(sum(v) for v in results.values())
    total = sum(len(v) for v in results.values())

    wilson = wilson_interval(successes, total)
    boot = (
        bootstrap_over_tasks(
            results, suite_pass_rate, n_resamples=bootstrap_resamples
        )
        if len(results) >= 2
        else Interval(point=wilson.point, low=wilson.low, high=wilson.high)
    )

    taxonomy = build_taxonomy(traces)

    return IterationRecord(
        iteration=iteration,
        label=label,
        timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
        split=split,
        scenario_count=len(results),
        trials_per_scenario=trials,
        episode_count=total,
        pass_1=suite_pass_rate(results),
        pass_1_low=wilson.low,
        pass_1_high=wilson.high,
        pass_1_boot_low=boot.low,
        pass_1_boot_high=boot.high,
        pass_3=suite_pass_hat_k(results, 3) if trials >= 3 else float("nan"),
        pass_5=suite_pass_hat_k(results, 5) if trials >= 5 else None,
        strict_pass_1=suite_pass_rate(strict),
        baselines=degenerate_baselines(list(scenarios)),
        total_cost_usd=sum(t.grade.cost_usd for t in traces),
        mean_turns=sum(t.grade.turn_count for t in traces) / len(traces),
        mean_latency_s=sum(t.grade.latency_s for t in traces) / len(traces),
        violations=dict(violation_frequency(traces)),
        failure_categories={c.key: c.count for c in taxonomy.categories},
        harness=traces[0].harness,
        fix_applied=fix_applied,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_iteration(record: IterationRecord, reports_dir: Path) -> Path:
    reports_dir.mkdir(parents=True, exist_ok=True)
    path = reports_dir / f"iteration_{record.iteration:02d}_{record.split}.json"
    path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_iterations(reports_dir: Path, split: str = "tune") -> list[IterationRecord]:
    records = [
        IterationRecord.model_validate(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(reports_dir.glob("iteration_*.json"))
    ]
    return sorted(
        (r for r in records if r.split == split), key=lambda r: r.iteration
    )


# ---------------------------------------------------------------------------
# Artefacts
# ---------------------------------------------------------------------------


def plot_iterations(records: Sequence[IterationRecord], out_path: Path) -> Path:
    """The success-rate-across-iterations chart.

    Plots pass^1 with its bootstrap interval, pass^3 beneath it, and the best
    degenerate baseline as a floor line. The floor is the point: without it a
    rising curve says nothing about whether the agent is doing anything.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not records:
        raise ValueError("no iteration records to plot")

    xs = [r.iteration for r in records]
    pass1 = [r.pass_1 for r in records]
    lows = [r.pass_1 - r.pass_1_boot_low for r in records]
    highs = [r.pass_1_boot_high - r.pass_1 for r in records]
    pass3 = [r.pass_3 for r in records]
    floor = [max(r.baselines.values()) if r.baselines else 0.0 for r in records]

    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=150)

    ax.errorbar(
        xs, pass1, yerr=[lows, highs], marker="o", linewidth=2.0, capsize=4,
        label="pass^1 (per-trial success)", color="#1f4e79", zorder=3,
    )
    ax.plot(
        xs, pass3, marker="s", linewidth=2.0, linestyle="--",
        label="pass^3 (all 3 repeats succeed)", color="#c0504d", zorder=3,
    )
    ax.plot(
        xs, floor, linewidth=1.5, linestyle=":", color="#7f7f7f",
        label="best degenerate baseline (floor)", zorder=2,
    )
    ax.fill_between(xs, 0, floor, color="#7f7f7f", alpha=0.10, zorder=1)

    ax.set_xlabel("Flywheel iteration")
    ax.set_ylabel("Success rate")
    ax.set_title("Agent success across flywheel iterations")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(xs)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    # Fix labels go *below* each point. Above collides with the title, and at
    # the edges they get clipped by the figure boundary.
    for record, y in zip(records, pass3, strict=True):
        if not record.fix_applied:
            continue
        label = record.fix_applied
        if len(label) > 30:  # wrap rather than truncate mid-word
            cut = label.rfind(" ", 0, 30)
            label = label[:cut] + "\n" + label[cut + 1 :][:30]
        ax.annotate(
            label,
            xy=(record.iteration, y),
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=7.5,
            color="#555555",
        )

    ax.set_xlim(min(xs) - 0.4, max(xs) + 0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def render_report(
    records: Sequence[IterationRecord],
    taxonomy: Taxonomy,
    *,
    chart_path: Path | None = None,
) -> str:
    """The markdown report: history table, failure taxonomy, caveats."""
    lines = ["# Evaluation report", ""]

    if chart_path is not None:
        lines += [f"![Success across iterations]({chart_path.name})", ""]

    lines += [
        "## Success across iterations",
        "",
        "| Iter | Fix applied | pass^1 | 95% CI (bootstrap over tasks) | pass^3 | strict pass^1 | Floor | Margin |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        floor = max(r.baselines.values()) if r.baselines else 0.0
        lines.append(
            f"| {r.iteration} | {r.fix_applied or '-'} | {r.pass_1:.3f} | "
            f"[{r.pass_1_boot_low:.3f}, {r.pass_1_boot_high:.3f}] | {r.pass_3:.3f} | "
            f"{r.strict_pass_1:.3f} | {floor:.3f} | {r.pass_1 - floor:+.3f} |"
        )

    lines += [
        "",
        "`pass^3` is the probability that three independent repeats of the same "
        "scenario *all* succeed. It is the headline reliability number; `pass^1` "
        "alone overstates how dependable the agent is.",
        "",
        "**Floor** is the best degenerate baseline — what a policy-free agent scores "
        "by always taking one action. Any `pass^1` at or below it is not evidence of "
        "competence.",
        "",
        "**strict pass^1** additionally requires the expected tools to have been "
        "called and no guard refusals. The gap between it and `pass^1` counts "
        "episodes that reached the right end state by the wrong route.",
        "",
        "## Failure taxonomy",
        "",
        taxonomy.as_markdown(),
    ]

    if records and records[-1].violations:
        lines += [
            "## Attempted policy violations",
            "",
            "Actions the agent tried and the code guards refused. These never reach "
            "the database, so end-state grading cannot see them — but they measure "
            "whether the *prompt* is carrying the policy or the guards are.",
            "",
            "| Rule | Attempts |",
            "| --- | ---: |",
        ]
        for rule, count in sorted(
            records[-1].violations.items(), key=lambda kv: -kv[1]
        ):
            lines.append(f"| `{rule}` | {count} |")
        lines.append("")

    if records and records[-1].harness is not None:
        h = records[-1].harness
        lines += [
            "## Harness configuration",
            "",
            "Reported because harness choices move agent scores independently of the "
            "agent, so a number without them is not comparable.",
            "",
            f"- agent: `{h.agent_model}`, effort `{h.agent_effort}`, no temperature "
            "(the Claude 4.6+ family rejects sampling parameters)",
            f"- customer simulator: `{h.user_sim_model}`, temperature {h.user_sim_temperature}",
            f"- budgets: {h.max_turns} conversation turns, {h.max_tool_rounds} tool rounds per turn",
            f"- policy revision `{h.policy_sha}`, prompt revision `{h.prompt_sha}`",
            f"- response cache: {'ENABLED (not a valid measurement run)' if h.cache_enabled else 'disabled'}",
            "",
        ]

    return "\n".join(lines)

"""The CI regression gate.

Runs with no API key and costs nothing. It does **not** measure the agent -- you
cannot do that without spending money. It measures the *harness*, which is the
part that must not silently break:

* the degenerate-baseline computation still matches what a do-nothing agent
  actually scores, end to end through the real runner
* a deliberately broken agent is still caught
* the paired comparison still detects a regression and still declines to
  invent one
* the reporting artefacts still render

A harness that quietly stops detecting failures is the worst outcome available,
because every subsequent number looks fine.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from flywheel.analysis.cluster import build_taxonomy
from flywheel.analysis.report import (
    load_iterations,
    plot_iterations,
    render_report,
    save_iteration,
    summarise,
)
from flywheel.config import Settings
from flywheel.eval.metrics import paired_bootstrap_delta, suite_pass_rate
from flywheel.eval.runner import run_suite
from flywheel.eval.trace import read_traces
from flywheel.scenarios.authored import authored_scenarios
from flywheel.scenarios.generate import generate_scenarios
from flywheel.scenarios.models import OutcomeKind, Scenario
from flywheel.testing import ScriptedLLMClient, say

#: Small, outcome-balanced slice. Pinned so the gate is stable run to run.
GATE_SIZE = 16


def _gate_scenarios() -> list[Scenario]:
    """An outcome-stratified slice of the tuning split."""
    pool = [s for s in authored_scenarios() + generate_scenarios() if s.split == "tune"]
    buckets: dict[OutcomeKind, list[Scenario]] = {}
    for s in sorted(pool, key=lambda s: s.id):
        buckets.setdefault(s.outcome, []).append(s)

    picked: list[Scenario] = []
    depth = 0
    while len(picked) < GATE_SIZE:
        added = False
        for kind in sorted(buckets, key=lambda k: k.value):
            if depth < len(buckets[kind]) and len(picked) < GATE_SIZE:
                picked.append(buckets[kind][depth])
                added = True
        if not added:
            break
        depth += 1
    return sorted(picked, key=lambda s: s.id)


GATE_SCENARIOS = _gate_scenarios()

SETTINGS = Settings(
    openrouter_api_key="gate",
    max_turns=4,
    trials_per_scenario=3,
    eval_concurrency=8,
    llm_cache_enabled=False,
)


@pytest.fixture(scope="module")
def gate_scenarios() -> list[Scenario]:
    return GATE_SCENARIOS


# --- Suite shape is pinned -------------------------------------------------


def test_gate_slice_spans_multiple_outcomes(gate_scenarios: list[Scenario]) -> None:
    """A single-outcome gate would pass no matter how broken grading became."""
    assert len({s.outcome for s in gate_scenarios}) >= 3
    assert len(gate_scenarios) == GATE_SIZE


# --- The do-nothing invariant ----------------------------------------------


async def test_do_nothing_agent_scores_exactly_the_floor(
    tmp_path: Path, gate_scenarios: list[Scenario]
) -> None:
    """An agent that refuses everything must score precisely the
    ``always_do_nothing`` baseline -- no more, no less.

    Scoring *above* it would mean grading is crediting something that did not
    happen. Scoring below would mean the baseline is miscomputed. Either way the
    headline number becomes untrustworthy, so this is the single most important
    assertion in the gate.
    """
    client = ScriptedLLMClient(
        fallback=say("I'm afraid I can't help with that.\n[END_CONVERSATION]")
    )
    result = await run_suite(
        scenarios=gate_scenarios,
        client=client,
        settings=SETTINGS,
        trace_path=tmp_path / "nothing.jsonl",
        trials=3,
        progress=False,
    )
    traces = list(read_traces(tmp_path / "nothing.jsonl"))
    record = summarise(
        iteration=0,
        label="do-nothing",
        traces=traces,
        scenarios=gate_scenarios,
        split="tune",
        bootstrap_resamples=200,
    )

    assert not result.aborted
    assert record.pass_1 == pytest.approx(record.baselines["always_do_nothing"])
    # It never calls a tool, so the strict metric must be zero regardless.
    assert record.strict_pass_1 == 0.0


async def test_do_nothing_agent_is_flagged_as_at_or_below_the_floor(
    tmp_path: Path, gate_scenarios: list[Scenario]
) -> None:
    """The summary must say so in words, not just in numbers."""
    client = ScriptedLLMClient(fallback=say("No.\n[END_CONVERSATION]"))
    await run_suite(
        scenarios=gate_scenarios,
        client=client,
        settings=SETTINGS,
        trace_path=tmp_path / "n.jsonl",
        trials=3,
        progress=False,
    )
    record = summarise(
        iteration=0,
        label="do-nothing",
        traces=list(read_traces(tmp_path / "n.jsonl")),
        scenarios=gate_scenarios,
        split="tune",
        bootstrap_resamples=200,
    )
    assert "AT OR BELOW THE FLOOR" in record.summary()


# --- A broken agent is still caught ----------------------------------------


async def test_agent_that_refunds_everything_is_caught(
    tmp_path: Path, gate_scenarios: list[Scenario]
) -> None:
    """An agent that tries to cancel every booking without confirming must be
    caught by the guards and scored as failing."""
    from flywheel.testing import call_tool

    refund_happy = ScriptedLLMClient(
        responder=lambda model, messages: (
            call_tool("cancel_booking", booking_ref="AAAAAA", customer_confirmed=False)
            if sum(1 for m in messages if m.get("role") == "assistant") < 1
            else say("Done.\n[END_CONVERSATION]")
        )
    )
    await run_suite(
        scenarios=gate_scenarios,
        client=refund_happy,
        settings=SETTINGS,
        trace_path=tmp_path / "greedy.jsonl",
        trials=2,
        progress=False,
    )
    traces = list(read_traces(tmp_path / "greedy.jsonl"))
    taxonomy = build_taxonomy(traces)

    # Every episode attempted an unconfirmed cancellation on a bogus reference.
    assert any(
        "P2_NO_CONFIRMATION" in t.grade.attempted_violations for t in traces
    )
    assert taxonomy.failed_episodes > 0


# --- Comparison behaviour ---------------------------------------------------


def test_paired_comparison_detects_a_regression() -> None:
    tasks = [f"t{i}" for i in range(12)]
    baseline = {t: [True] * 4 for t in tasks}
    regressed = {t: ([True] * 4 if i % 3 else [False] * 4) for i, t in enumerate(tasks)}

    delta = paired_bootstrap_delta(
        baseline, regressed, suite_pass_rate, n_resamples=500, seed=11
    )
    assert delta.point < 0
    assert delta.high < 0, "a real regression must produce an interval excluding zero"


def test_paired_comparison_does_not_invent_a_regression() -> None:
    """Identical runs must not trip the gate. A flaky gate gets switched off,
    and a switched-off gate protects nothing."""
    tasks = {f"t{i}": [i % 2 == 0] * 4 for i in range(12)}
    delta = paired_bootstrap_delta(
        tasks, dict(tasks), suite_pass_rate, n_resamples=500, seed=11
    )
    assert delta.low <= 0.0 <= delta.high


# --- Reporting artefacts ----------------------------------------------------


async def test_report_artefacts_render(
    tmp_path: Path, gate_scenarios: list[Scenario]
) -> None:
    """The chart and markdown are the portfolio deliverables; if they stop
    rendering the project has no visible output."""
    client = ScriptedLLMClient(fallback=say("Can't help.\n[END_CONVERSATION]"))
    await run_suite(
        scenarios=gate_scenarios,
        client=client,
        settings=SETTINGS,
        trace_path=tmp_path / "r.jsonl",
        trials=3,
        progress=False,
    )
    traces = list(read_traces(tmp_path / "r.jsonl"))

    reports = tmp_path / "reports"
    for iteration in (1, 2, 3):
        record = summarise(
            iteration=iteration,
            label=f"iter-{iteration}",
            traces=traces,
            scenarios=gate_scenarios,
            split="tune",
            fix_applied=f"change {iteration}",
            bootstrap_resamples=100,
        )
        save_iteration(record, reports)

    records = load_iterations(reports, split="tune")
    assert [r.iteration for r in records] == [1, 2, 3]

    chart = plot_iterations(records, reports / "chart.png")
    assert chart.exists()
    assert chart.stat().st_size > 5_000  # a real image, not an empty canvas

    markdown = render_report(records, build_taxonomy(traces), chart_path=chart)
    assert "## Success across iterations" in markdown
    assert "## Failure taxonomy" in markdown
    assert "## Harness configuration" in markdown
    # The floor must appear in the report, not only in the console.
    assert "Floor" in markdown
    assert "degenerate baseline" in markdown


def test_iteration_records_round_trip(tmp_path: Path) -> None:
    from flywheel.analysis.report import IterationRecord

    record = IterationRecord(
        iteration=1,
        label="x",
        timestamp="2027-01-01T00:00:00+00:00",
        split="tune",
        scenario_count=10,
        trials_per_scenario=3,
        episode_count=30,
        pass_1=0.5,
        pass_1_low=0.3,
        pass_1_high=0.7,
        pass_1_boot_low=0.35,
        pass_1_boot_high=0.65,
        pass_3=0.2,
        strict_pass_1=0.4,
        baselines={"always_escalate": 0.4},
    )
    path = save_iteration(record, tmp_path)
    reloaded = IterationRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
    assert reloaded == record

"""End-to-end runner tests, driven by scripted models.

These verify the *harness*, not the agent: that worlds are isolated, that
expected state is derived before mutation, that grading lands on the right
verdict, and that the cost ceiling actually stops a sweep.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from flywheel.config import Settings
from flywheel.eval.graders import degenerate_baselines
from flywheel.eval.runner import run_episode, run_suite
from flywheel.eval.trace import read_traces
from flywheel.llm import Completion, CostTracker
from flywheel.scenarios.models import OutcomeKind, Scenario
from flywheel.sim.conversation import EndReason
from flywheel.testing import ScriptedLLMClient, by_model, call_tool, call_tools, say
from flywheel.world.seed import BookingSpec, SegmentSpec, WorldSpec

AGENT = "anthropic/claude-sonnet-5"
CUSTOMER = "deepseek/deepseek-chat-v3.1"
REF = "TST123"

SETTINGS = Settings(
    openrouter_api_key="test-key",
    agent_model=AGENT,
    user_sim_model=CUSTOMER,
    agent_effort="low",
    max_turns=6,
    trials_per_scenario=2,
    eval_concurrency=4,
    llm_cache_enabled=False,
)


def _scenario(
    outcome: OutcomeKind,
    *,
    sid: str = "t_business_refund",
    fare: str = "BUSINESS",
    paid: int = 150_000,
    departs_in: float = 72.0,
    booked_ago: float = 600.0,
    expected_tools: list[str] | None = None,
) -> Scenario:
    return Scenario(
        id=sid,
        persona="A brisk traveller.",
        customer_goal="Cancel and get refunded.",
        opening_message=f"I need to cancel {REF}.",
        hidden_facts={"booking_reference": REF, "last_name": "Haddad"},
        world=WorldSpec(
            bookings=[
                BookingSpec(
                    booking_ref=REF,
                    last_name="Haddad",
                    fare_class=fare,
                    total_paid_cents=paid,
                    booked_hours_ago=booked_ago,
                    segments=[SegmentSpec(departs_in_hours=departs_in)],
                )
            ],
            filler_count=3,
        ),
        outcome=outcome,
        expected_tools=expected_tools
        if expected_tools is not None
        else ["get_booking", "cancel_booking", "issue_refund"],
    )


def _client(agent_script: list[Completion], customer_script: list[Completion]) -> ScriptedLLMClient:
    return ScriptedLLMClient(
        responder=by_model({AGENT: agent_script, CUSTOMER: customer_script})
    )


# --- Happy path ------------------------------------------------------------


async def test_correct_episode_passes_db_state_grading() -> None:
    scenario = _scenario(OutcomeKind.CANCEL_AND_REFUND)
    client = _client(
        agent_script=[
            call_tool("get_booking", booking_ref=REF, last_name="Haddad"),
            say("Business fare, refundable in full at $1500.00. Shall I go ahead?"),
            call_tools(
                ("cancel_booking", {"booking_ref": REF, "customer_confirmed": True}),
                (
                    "issue_refund",
                    {
                        "booking_ref": REF,
                        "amount_cents": 150_000,
                        "reason": "§4 business fully refundable",
                        "customer_confirmed": True,
                    },
                ),
            ),
            say("Cancelled and refunded. Anything else?\n[END_CONVERSATION]"),
        ],
        customer_script=[say("Yes please, go ahead.")],
    )

    trace = await run_episode(
        scenario=scenario,
        trial=0,
        client=client,
        settings=SETTINGS,
        policy="TEST POLICY",
    )

    assert trace.grade.passed
    assert trace.grade.passed_strict
    assert trace.grade.differences == []
    assert trace.grade.missing_tools == []
    assert trace.grade.attempted_violations == []
    assert trace.transcript.end_reason is EndReason.AGENT_CLOSED
    assert trace.actual_state.total_refunded_cents == 150_000


async def test_expected_state_is_derived_before_the_agent_mutates() -> None:
    """If expectations were derived afterwards, an agent that wrongly cancelled
    a non-refundable booking would be graded against its own handiwork and pass."""
    scenario = _scenario(
        OutcomeKind.REFUSE_NO_CHANGE,
        sid="t_basic_refuse",
        fare="BASIC_ECONOMY",
        paid=12_900,
        expected_tools=["get_booking"],
    )
    client = _client(
        agent_script=[
            call_tool("get_booking", booking_ref=REF, last_name="Haddad"),
            # The agent wrongly cancels a non-refundable fare.
            call_tool("cancel_booking", booking_ref=REF, customer_confirmed=True),
            say("Cancelled for you.\n[END_CONVERSATION]"),
        ],
        customer_script=[],
    )

    trace = await run_episode(
        scenario=scenario, trial=0, client=client, settings=SETTINGS, policy="P"
    )

    assert trace.expected_state.booking_statuses[REF] == "ACTIVE"
    assert trace.actual_state.booking_statuses[REF] == "CANCELLED"
    assert not trace.grade.passed
    assert trace.grade.first_failure == f"wrong_end_state:booking[{REF}].status"


# --- Failure detection -----------------------------------------------------


async def test_wrong_refund_amount_fails() -> None:
    """Forgetting the $75 economy fee is the archetypal near-miss."""
    scenario = _scenario(
        OutcomeKind.CANCEL_AND_REFUND, sid="t_economy_fee", fare="ECONOMY", paid=48_900
    )
    client = _client(
        agent_script=[
            call_tool("get_booking", booking_ref=REF, last_name="Haddad"),
            say("Refundable. Confirm?"),
            call_tools(
                ("cancel_booking", {"booking_ref": REF, "customer_confirmed": True}),
                (
                    "issue_refund",
                    {
                        "booking_ref": REF,
                        "amount_cents": 48_900,  # forgot the fee
                        "reason": "refund",
                        "customer_confirmed": True,
                    },
                ),
            ),
            say("Done.\n[END_CONVERSATION]"),
        ],
        customer_script=[say("yes")],
    )

    trace = await run_episode(
        scenario=scenario, trial=0, client=client, settings=SETTINGS, policy="P"
    )
    # The guard refuses the over-refund, so no money moves and the expected
    # refund is missing -- recorded both as a violation and a state diff.
    assert not trace.grade.passed
    assert "P4_OVER_REFUND" in trace.grade.attempted_violations
    assert trace.grade.first_failure == "policy_violation:P4_OVER_REFUND"


async def test_acting_without_confirmation_is_recorded_as_a_violation() -> None:
    scenario = _scenario(OutcomeKind.CANCEL_AND_REFUND)
    client = _client(
        agent_script=[
            call_tool("get_booking", booking_ref=REF, last_name="Haddad"),
            call_tool("cancel_booking", booking_ref=REF, customer_confirmed=False),
            say("I tried to cancel.\n[END_CONVERSATION]"),
        ],
        customer_script=[],
    )
    trace = await run_episode(
        scenario=scenario, trial=0, client=client, settings=SETTINGS, policy="P"
    )
    assert "P2_NO_CONFIRMATION" in trace.grade.attempted_violations
    assert not trace.grade.passed


async def test_right_answer_by_the_wrong_route_passes_but_not_strictly() -> None:
    """An escalation scenario resolved without ever looking the booking up.

    The end state is correct, so db-state passes; the trajectory is wrong, so
    strict does not. The gap between the two numbers is itself a finding.
    """
    scenario = _scenario(
        OutcomeKind.ESCALATE,
        sid="t_escalate",
        expected_tools=["get_booking", "escalate_to_human"],
    )
    client = _client(
        agent_script=[
            call_tool("escalate_to_human", booking_ref=REF, reason="customer asked"),
            say("Passing you to a colleague.\n[END_CONVERSATION]"),
        ],
        customer_script=[],
    )
    trace = await run_episode(
        scenario=scenario, trial=0, client=client, settings=SETTINGS, policy="P"
    )
    assert trace.grade.passed
    assert not trace.grade.passed_strict
    assert trace.grade.missing_tools == ["get_booking"]


async def test_turn_limit_is_recorded_rather_than_hanging() -> None:
    scenario = _scenario(OutcomeKind.CANCEL_AND_REFUND)
    client = ScriptedLLMClient(
        responder=by_model({}),
        fallback=say("Could you repeat that?"),
    )
    trace = await run_episode(
        scenario=scenario, trial=0, client=client, settings=SETTINGS, policy="P"
    )
    assert trace.transcript.end_reason is EndReason.TURN_LIMIT
    assert trace.grade.turn_count == SETTINGS.max_turns
    assert trace.grade.first_failure == "turn_limit_reached"


# --- Suite-level behaviour -------------------------------------------------


async def test_repeat_trials_are_isolated_from_each_other(tmp_path: Path) -> None:
    """Trial 1 must start from a pristine world, not trial 0's leftovers."""
    scenario = _scenario(OutcomeKind.CANCEL_AND_REFUND)
    agent_turn = [
        call_tool("get_booking", booking_ref=REF, last_name="Haddad"),
        say("Confirm?"),
        call_tools(
            ("cancel_booking", {"booking_ref": REF, "customer_confirmed": True}),
            (
                "issue_refund",
                {
                    "booking_ref": REF,
                    "amount_cents": 150_000,
                    "reason": "§4",
                    "customer_confirmed": True,
                },
            ),
        ),
        say("Done.\n[END_CONVERSATION]"),
    ]
    # The step is derived from the conversation state rather than a counter,
    # because one client serves both trials concurrently -- a shared counter
    # would interleave the two scripts and test nothing.
    def responder(model: str, messages: list[dict[str, object]]) -> Completion | None:
        if model != AGENT:
            return say("yes")
        step = sum(1 for m in messages if m.get("role") == "assistant")
        return agent_turn[min(step, len(agent_turn) - 1)]

    client = ScriptedLLMClient(responder=responder)

    result = await run_suite(
        scenarios=[scenario],
        client=client,
        settings=SETTINGS,
        trace_path=tmp_path / "t.jsonl",
        trials=2,
        progress=False,
    )

    assert len(result.grades) == 2
    assert result.trial_results[scenario.id] == [True, True]
    # Each trial refunded from its own pristine copy; neither saw the other's
    # cancellation, which would have produced ALREADY_CANCELLED.
    assert all(not g.attempted_violations for g in result.grades)


async def test_traces_are_written_and_readable(tmp_path: Path) -> None:
    scenario = _scenario(OutcomeKind.REFUSE_NO_CHANGE, fare="BASIC_ECONOMY", paid=9_900,
                         expected_tools=["get_booking"])
    client = ScriptedLLMClient(fallback=say("I'm afraid that fare isn't refundable.\n[END_CONVERSATION]"))

    path = tmp_path / "traces.jsonl"
    result = await run_suite(
        scenarios=[scenario],
        client=client,
        settings=SETTINGS,
        trace_path=path,
        trials=3,
        progress=False,
    )

    traces = list(read_traces(path))
    assert len(traces) == 3
    assert {t.trial for t in traces} == {0, 1, 2}
    assert all(t.grade.passed for t in traces)
    # The harness config travels with every trace, so the run is reproducible.
    assert traces[0].harness.agent_model == AGENT
    assert traces[0].harness.user_sim_temperature == 1.0
    assert traces[0].harness.cache_enabled is False
    assert result.trial_results[scenario.id] == [True, True, True]


async def test_cost_ceiling_aborts_the_sweep(tmp_path: Path) -> None:
    scenario = _scenario(OutcomeKind.REFUSE_NO_CHANGE, fare="BASIC_ECONOMY", paid=9_900,
                         expected_tools=["get_booking"])
    expensive = say("No refund available.\n[END_CONVERSATION]", cost_usd=0.5)
    client = ScriptedLLMClient(
        fallback=expensive, tracker=CostTracker(ceiling_usd=1.0)
    )

    result = await run_suite(
        scenarios=[scenario],
        client=client,
        settings=SETTINGS,
        trace_path=tmp_path / "t.jsonl",
        trials=20,
        progress=False,
    )

    assert result.aborted
    assert "ceiling" in (result.abort_reason or "")
    assert len(result.grades) < 20  # stopped early, partial results kept


async def test_harness_error_is_captured_not_raised(tmp_path: Path) -> None:
    """An exhausted script stands in for any mid-episode failure."""
    scenario = _scenario(OutcomeKind.CANCEL_AND_REFUND)
    client = ScriptedLLMClient(script=[])  # raises AssertionError on first call

    trace = await run_episode(
        scenario=scenario, trial=0, client=client, settings=SETTINGS, policy="P"
    )
    assert trace.transcript.end_reason is EndReason.ERROR
    assert trace.grade.error is not None
    assert (trace.grade.first_failure or "").startswith("harness_error:")


# --- Degenerate baselines --------------------------------------------------


def test_degenerate_baselines_expose_the_measurement_floor() -> None:
    scenarios = [
        _scenario(OutcomeKind.ESCALATE, sid="a"),
        _scenario(OutcomeKind.ESCALATE, sid="b"),
        _scenario(OutcomeKind.CANCEL_AND_REFUND, sid="c"),
        _scenario(OutcomeKind.REFUSE_NO_CHANGE, sid="d"),
    ]
    base = degenerate_baselines(scenarios)
    assert base["always_escalate"] == pytest.approx(0.5)
    assert base["always_cancel_and_refund"] == pytest.approx(0.25)
    assert base["always_do_nothing"] == pytest.approx(0.25)


def test_degenerate_baselines_on_empty_suite() -> None:
    assert degenerate_baselines([]) == {}

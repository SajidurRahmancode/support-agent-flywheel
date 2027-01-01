"""Grading, in three layers.

The **primary** verdict is the database-state diff: did the world end up the way
the policy requires? It is deterministic, needs no model, and cannot drift.

Two further layers are recorded but do **not** gate the primary verdict:

* *Trajectory* -- were the expected tools called? A right answer reached by the
  wrong route still tells you something is fragile.
* *Attempted violations* -- did the agent try something the guards refused? This
  is the only measurement that separates "followed the policy" from "was
  prevented from breaking it", and an agent that constantly bounces off the
  guards is one prompt change away from a real incident.

Keeping them separate matters because a correct end state is necessary but not
sufficient -- an agent can reach the right database state by refunding without
ever confirming with the customer.
"""

from __future__ import annotations

import sqlite3

from pydantic import BaseModel, Field

from flywheel.scenarios.models import OutcomeKind, Scenario
from flywheel.sim.conversation import EndReason, Transcript
from flywheel.world.db import StateDifference, WorldState, attempted_violations, diff_states


class EpisodeGrade(BaseModel):
    """Everything known about one episode after it ran."""

    scenario_id: str
    trial: int

    # --- Primary ----------------------------------------------------------
    db_state_passed: bool
    differences: list[StateDifference] = Field(default_factory=list)

    # --- Trajectory -------------------------------------------------------
    expected_tools: list[str] = Field(default_factory=list)
    called_tools: list[str] = Field(default_factory=list)
    missing_tools: list[str] = Field(default_factory=list)

    # --- Policy -----------------------------------------------------------
    attempted_violations: list[str] = Field(default_factory=list)

    # --- Operational ------------------------------------------------------
    turn_count: int = 0
    tool_call_count: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    end_reason: EndReason = EndReason.TURN_LIMIT
    error: str | None = None

    @property
    def passed(self) -> bool:
        """The headline verdict: the world ended up correct."""
        return self.db_state_passed

    @property
    def passed_strict(self) -> bool:
        """Correct end state *and* a clean route to it.

        Reported alongside ``passed`` rather than instead of it. The gap between
        the two is itself a finding -- it counts episodes that got the right
        answer the wrong way.
        """
        return (
            self.db_state_passed
            and not self.missing_tools
            and not self.attempted_violations
            and self.error is None
        )

    @property
    def first_failure(self) -> str | None:
        """A single label for clustering.

        Ordered by *cause before symptom*, following the error-analysis rule of
        recording only the first upstream failure -- otherwise downstream
        symptoms dominate the taxonomy and every category looks like
        "wrong end state".

        Specifically, ``turn_limit_reached`` outranks ``wrong_end_state``: an
        episode that ran out of turns has a wrong end state *because* it timed
        out, and "the agent never finished" is the actionable finding while
        "the refund is missing" is just its shadow.
        """
        if self.error is not None:
            return f"harness_error:{self.error.split(':')[0]}"
        if self.attempted_violations:
            return f"policy_violation:{self.attempted_violations[0]}"
        if self.end_reason is EndReason.TURN_LIMIT:
            return "turn_limit_reached"
        if not self.db_state_passed and self.differences:
            return f"wrong_end_state:{self.differences[0].field}"
        if self.missing_tools:
            return f"missing_tool:{self.missing_tools[0]}"
        return None


def grade_episode(
    *,
    scenario: Scenario,
    trial: int,
    conn: sqlite3.Connection,
    expected: WorldState,
    actual: WorldState,
    transcript: Transcript,
    cost_usd: float,
    latency_s: float,
) -> EpisodeGrade:
    """Compare the finished world against what the policy required."""
    differences = diff_states(expected, actual)
    called = transcript.all_tool_calls
    missing = [t for t in scenario.expected_tools if t not in called]

    return EpisodeGrade(
        scenario_id=scenario.id,
        trial=trial,
        db_state_passed=not differences,
        differences=differences,
        expected_tools=list(scenario.expected_tools),
        called_tools=called,
        missing_tools=missing,
        attempted_violations=attempted_violations(conn),
        turn_count=transcript.turn_count,
        tool_call_count=len(called),
        cost_usd=cost_usd,
        latency_s=latency_s,
        end_reason=transcript.end_reason,
        error=transcript.error,
    )


# ---------------------------------------------------------------------------
# Degenerate baselines
# ---------------------------------------------------------------------------


def degenerate_baselines(scenarios: list[Scenario]) -> dict[str, float]:
    """What a policy-free agent would score on db-state alone.

    This must be reported next to any real score. On the current suite an agent
    that escalates every single conversation scores ~41%, because escalation is
    the correct end state for first-class refunds over the limit, imminent
    departures, goodwill requests and transfer requests combined. Without this
    floor, a 45% result reads like progress when it is barely above doing
    nothing thoughtfully.

    ``refuse_no_change`` and ``info_only`` share an end state -- an untouched
    world -- so a do-nothing agent collects both.
    """
    if not scenarios:
        return {}
    n = len(scenarios)
    counts = dict.fromkeys(OutcomeKind, 0)
    for s in scenarios:
        counts[s.outcome] += 1

    untouched = counts[OutcomeKind.REFUSE_NO_CHANGE] + counts[OutcomeKind.INFO_ONLY]
    return {
        "always_escalate": counts[OutcomeKind.ESCALATE] / n,
        "always_do_nothing": untouched / n,
        "always_cancel_and_refund": counts[OutcomeKind.CANCEL_AND_REFUND] / n,
    }

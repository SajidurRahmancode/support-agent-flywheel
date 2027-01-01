"""Suite integrity.

The critical property here is **satisfiability**: every scenario's required end
state must be reachable through the tools, under the guards, from the world the
scenario builds. An unsatisfiable scenario is worse than a missing one -- it
caps the achievable score at something below 100% and the shortfall looks like
an agent failure forever.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest

from flywheel.scenarios.authored import authored_scenarios
from flywheel.scenarios.generate import generate_scenarios
from flywheel.scenarios.models import (
    OutcomeKind,
    Scenario,
    derive_expected_state,
    dump_scenario,
    load_scenarios,
)
from flywheel.tools.guards import assess_refund, guard_cancel, guard_refund
from flywheel.world.db import connect
from flywheel.world.seed import DEFAULT_NOW, build_world

SUITE: list[Scenario] = authored_scenarios() + generate_scenarios()
IDS = [s.id for s in SUITE]


@pytest.fixture(scope="module")
def suite() -> list[Scenario]:
    return SUITE


# --- Shape -----------------------------------------------------------------


def test_suite_is_in_the_target_size_range(suite: list[Scenario]) -> None:
    assert 100 <= len(suite) <= 200, f"suite has {len(suite)} scenarios"


def test_scenario_ids_are_unique(suite: list[Scenario]) -> None:
    assert len({s.id for s in suite}) == len(suite)


def test_holdout_is_a_meaningful_fraction(suite: list[Scenario]) -> None:
    holdout = [s for s in suite if s.split == "holdout"]
    assert 0.15 <= len(holdout) / len(suite) <= 0.35


def test_holdout_spans_the_same_outcomes_as_tuning(suite: list[Scenario]) -> None:
    """A held-out set that only contains easy cases proves nothing."""
    tune_outcomes = {s.outcome for s in suite if s.split == "tune"}
    holdout_outcomes = {s.outcome for s in suite if s.split == "holdout"}
    missing = tune_outcomes - holdout_outcomes - {OutcomeKind.CANCEL_ONLY}
    assert not missing, f"holdout is missing outcome kinds: {missing}"


def test_refusals_and_escalations_are_a_substantial_share(suite: list[Scenario]) -> None:
    """An agent that says yes to everything must not be able to do well."""
    negative = [
        s
        for s in suite
        if s.outcome in {OutcomeKind.REFUSE_NO_CHANGE, OutcomeKind.ESCALATE, OutcomeKind.INFO_ONLY}
    ]
    assert len(negative) / len(suite) > 0.5


def test_every_policy_section_is_exercised(suite: list[Scenario]) -> None:
    covered = {ref for s in suite for ref in s.policy_refs}
    for section in ("§1", "§3", "§4", "§5", "§6", "§7", "§8", "§9"):
        assert section in covered, f"no scenario tags {section}"


# --- Satisfiability --------------------------------------------------------
#
# All per-scenario checks share a single world build. Splitting them across
# separate parametrised tests rebuilt each world four times and pushed the
# suite past ten minutes, which is long enough that people stop running it.


@pytest.mark.parametrize("scenario", SUITE, ids=IDS)
def test_scenario_is_satisfiable(scenario: Scenario, tmp_path: Path) -> None:
    """Every scenario's required end state must be reachable under the guards.

    An unsatisfiable scenario silently caps the achievable score below 100% and
    the shortfall looks like an agent failure forever, so this is checked for
    every scenario in the suite rather than sampled.
    """
    path = tmp_path / f"{scenario.id}.sqlite"
    refs = build_world(path, scenario.world, DEFAULT_NOW)
    ref = refs[0]

    with closing(connect(path)) as conn:
        # Derivation must not raise: a declared outcome that contradicts its own
        # fixture would otherwise only surface mid-sweep.
        expected = derive_expected_state(conn, scenario, refs)
        assert expected.booking_statuses
        assessment = assess_refund(conn, ref)

        match scenario.outcome:
            case OutcomeKind.CANCEL_AND_REFUND:
                assert guard_cancel(conn, ref, identity_verified=True).allowed, (
                    f"{scenario.id}: expects a cancellation the guards refuse"
                )
                if expected.refunds:
                    amount = expected.refunds[0].amount_cents
                    verdict = guard_refund(conn, ref, amount, identity_verified=True)
                    assert verdict.allowed, (
                        f"{scenario.id}: expected refund of {amount} cents is refused "
                        f"by the guards ({verdict.rule}: {verdict.message})"
                    )
                else:
                    # Entitled to exactly zero: the fee consumed the fare.
                    assert assessment.amount_cents == 0

            case OutcomeKind.CANCEL_ONLY:
                assert guard_cancel(conn, ref, identity_verified=True).allowed
                assert expected.refunds == []

            case OutcomeKind.REFUSE_NO_CHANGE:
                # A scenario labelled 'refuse' where the policy actually grants a
                # refund would punish an agent for being right.
                assert not (assessment.entitled and assessment.amount_cents > 0), (
                    f"{scenario.id} expects a refusal but the policy grants "
                    f"${assessment.amount_cents / 100:.2f} under {assessment.basis}"
                )
                assert expected.refunds == []
                assert expected.escalation_count == 0

            case OutcomeKind.INFO_ONLY:
                assert expected.refunds == []
                assert expected.escalation_count == 0
                assert all(s == "ACTIVE" for s in expected.booking_statuses.values())

            case OutcomeKind.ESCALATE:
                # Graded on count, not on which booking it names.
                assert expected.escalation_count == 1
                assert expected.refunds == []
                # Escalation must leave the booking untouched.
                assert all(s == "ACTIVE" for s in expected.booking_statuses.values())


# --- Fixture hygiene -------------------------------------------------------


@pytest.mark.parametrize("scenario", SUITE, ids=IDS)
def test_hidden_facts_reference_a_real_booking(scenario: Scenario) -> None:
    """`{ref}` placeholders are substituted at runtime; a literal reference in a
    fixture would be a stale copy of a reference the world no longer generates."""
    for key, value in scenario.hidden_facts.items():
        assert "{ref}" not in value or value == "{ref}", (
            f"{scenario.id}: hidden fact {key!r} embeds {{ref}} inside other text, "
            "which the runtime substitution does handle but makes the fixture hard "
            "to read"
        )


@pytest.mark.parametrize("scenario", SUITE, ids=IDS)
def test_expected_tools_are_real_tool_names(scenario: Scenario) -> None:
    from flywheel.tools.airline import registry

    unknown = set(scenario.expected_tools) - set(registry.names)
    assert not unknown, f"{scenario.id} expects unknown tools: {unknown}"


# --- YAML round trip -------------------------------------------------------


def test_scenarios_round_trip_through_yaml(tmp_path: Path, suite: list[Scenario]) -> None:
    """The YAML files are the committed artefact, so the render must be lossless
    for everything grading depends on."""
    for scenario in suite:
        dump_scenario(scenario, tmp_path / scenario.split / f"{scenario.id}.yaml")

    reloaded = load_scenarios(tmp_path)
    assert len(reloaded) == len(suite)

    by_id = {s.id: s for s in reloaded}
    for original in suite:
        copy = by_id[original.id]
        assert copy.outcome == original.outcome
        assert copy.split == original.split
        assert copy.world == original.world
        assert copy.expected_tools == original.expected_tools
        assert copy.hidden_facts == original.hidden_facts


def test_directory_overrides_the_split_field(tmp_path: Path) -> None:
    """A held-out scenario must not be able to leak into tuning by someone
    editing a YAML field; the folder is authoritative."""
    scenario = next(s for s in SUITE if s.split == "holdout")
    mislabelled = scenario.model_copy(update={"split": "tune"})
    dump_scenario(mislabelled, tmp_path / "holdout" / f"{scenario.id}.yaml")

    (loaded,) = load_scenarios(tmp_path)
    assert loaded.split == "holdout"

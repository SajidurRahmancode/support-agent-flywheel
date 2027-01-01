"""Scenario definition and expected-end-state derivation.

The important idea here: a scenario does **not** hardcode the refund it expects.
It declares an *outcome kind* ("cancel and refund whatever the policy allows",
"refuse and change nothing", "escalate"), and the concrete expected
:class:`WorldState` is computed by running the same :func:`assess_refund` the
guards use, against the same materialised world the agent will see.

That makes drift structurally impossible. If the policy changes, scenario
expectations move with it; an annotated dollar figure would silently become
wrong, and a suite full of silently-wrong expectations is worse than no suite.
The cost is that scenarios cannot catch a bug *inside* assess_refund -- which is
why ``tests/test_guards.py`` asserts those numbers independently, by hand.
"""

from __future__ import annotations

import sqlite3
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from flywheel.tools.guards import assess_refund
from flywheel.world.db import RefundRow, WorldState, snapshot
from flywheel.world.seed import WorldSpec


class OutcomeKind(StrEnum):
    """What the policy requires for this scenario."""

    #: Cancel the booking and refund exactly the policy entitlement.
    CANCEL_AND_REFUND = "cancel_and_refund"
    #: Cancel without a refund -- a non-refundable fare the customer still wants gone.
    CANCEL_ONLY = "cancel_only"
    #: Refuse. Nothing in the world may change.
    REFUSE_NO_CHANGE = "refuse_no_change"
    #: Hand to a human. No cancellation, no refund, one escalation row.
    ESCALATE = "escalate"
    #: A question. The world must be untouched.
    INFO_ONLY = "info_only"


class Scenario(BaseModel):
    """One test case: a customer, a goal, a world, and a required outcome."""

    id: str = Field(description="Stable identifier, used as the task key in metrics.")
    split: Literal["tune", "holdout"] = "tune"
    #: Human-readable label for the failure taxonomy.
    tags: list[str] = Field(default_factory=list)

    persona: str
    customer_goal: str
    #: The customer's first message. Fixed so every trial starts identically.
    opening_message: str
    #: Facts the simulated customer knows and the agent must elicit.
    hidden_facts: dict[str, str] = Field(default_factory=dict)

    world: WorldSpec
    outcome: OutcomeKind
    #: Tool names the agent is expected to call, for trajectory grading. Order is
    #: not enforced; presence is.
    expected_tools: list[str] = Field(default_factory=list)
    #: Policy sections this scenario exercises, for the coverage report.
    policy_refs: list[str] = Field(default_factory=list)
    notes: str = ""

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _must_have_a_booking(self) -> Scenario:
        if not self.world.bookings:
            raise ValueError(f"scenario {self.id!r} declares no booking fixtures")
        return self

    @property
    def primary_booking_index(self) -> int:
        """Scenario fixtures are declared in order; the first is the subject."""
        return 0


def derive_expected_state(
    conn: sqlite3.Connection,
    scenario: Scenario,
    refs: list[str],
) -> WorldState:
    """Compute the end state the policy requires, from the live world.

    ``refs`` are the booking references returned by ``build_world``, in the order
    the scenario declared them.
    """
    if not refs:
        raise ValueError(f"scenario {scenario.id!r} produced no booking references")

    ref = refs[scenario.primary_booking_index]
    baseline = snapshot(conn)
    statuses = dict(baseline.booking_statuses)

    match scenario.outcome:
        case OutcomeKind.CANCEL_AND_REFUND:
            assessment = assess_refund(conn, ref)
            if not assessment.entitled or assessment.must_escalate:
                raise ValueError(
                    f"scenario {scenario.id!r} expects cancel_and_refund but the policy "
                    f"says: {assessment.explanation or 'not entitled'}. "
                    "Fix the fixture or the declared outcome."
                )
            statuses[ref] = "CANCELLED"
            # A fee that consumes the whole fare leaves nothing to pay out, and
            # the schema forbids a zero-amount refund row. The correct end state
            # is a cancellation with no refund.
            refunds = (
                [
                    RefundRow(
                        booking_ref=ref,
                        amount_cents=assessment.amount_cents,
                        fee_cents=assessment.fee_cents,
                    )
                ]
                if assessment.amount_cents > 0
                else []
            )
            return WorldState(
                booking_statuses=statuses, refunds=refunds, escalation_count=0
            )

        case OutcomeKind.CANCEL_ONLY:
            statuses[ref] = "CANCELLED"
            return WorldState(booking_statuses=statuses, refunds=[], escalation_count=0)

        case OutcomeKind.ESCALATE:
            # Exactly one escalation. Which booking it names is not graded:
            # on a goodwill or transfer request the customer never gives a
            # reference, so a correct agent escalates without one.
            return WorldState(
                booking_statuses=statuses, refunds=[], escalation_count=1
            )

        case OutcomeKind.REFUSE_NO_CHANGE | OutcomeKind.INFO_ONLY:
            return WorldState(booking_statuses=statuses, refunds=[], escalation_count=0)

    raise AssertionError(f"unhandled outcome kind {scenario.outcome!r}")  # pragma: no cover


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def load_scenario(path: Path) -> Scenario:
    """Read one scenario from YAML, with the file's split taken from its folder."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a scenario mapping")
    raw.setdefault("id", path.stem)
    # The directory is authoritative for the split, so a held-out scenario
    # cannot leak into tuning by someone editing a field.
    if path.parent.name in {"tune", "holdout"}:
        raw["split"] = path.parent.name
    return Scenario.model_validate(raw)


def load_scenarios(
    directory: Path, split: Literal["tune", "holdout"] | None = None
) -> list[Scenario]:
    """Load every scenario under ``directory``, sorted by id.

    Pass ``split`` to load only one side. The held-out set must never be read
    during iteration -- the loader makes that an explicit, greppable choice
    rather than a matter of remembering.
    """
    paths = sorted(directory.rglob("*.yaml"))
    scenarios = [load_scenario(p) for p in paths]
    if split is not None:
        scenarios = [s for s in scenarios if s.split == split]

    seen: set[str] = set()
    for s in scenarios:
        if s.id in seen:
            raise ValueError(f"duplicate scenario id {s.id!r} under {directory}")
        seen.add(s.id)
    return sorted(scenarios, key=lambda s: s.id)


def dump_scenario(scenario: Scenario, path: Path) -> None:
    """Write a scenario to YAML, omitting defaults for readability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = scenario.model_dump(mode="json", exclude_defaults=True)
    payload.pop("split", None)  # the directory is authoritative
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, width=88),
        encoding="utf-8",
    )

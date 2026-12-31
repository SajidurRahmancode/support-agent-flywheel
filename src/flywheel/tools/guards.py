"""Policy enforced in code.

Every rule in ``world/policy.md`` appears twice on purpose: once as prose in the
agent's system prompt, and once here as an executable check. That duplication is
the experiment. The prompt copy is what the agent is *asked* to follow; this copy
is what the world actually *permits*. The gap between them -- calls the agent
attempted and the guards refused -- is recorded in ``audit_log`` and reported as
a first-class metric, which separates "the agent understood the policy" from
"the end state happened to be right".

Section numbers in :class:`PolicyRule` refer to ``world/policy.md``.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import cast

from pydantic import BaseModel

from flywheel.world.db import get_now

# --- Policy constants (single source of truth for the numbers) -------------

REFUND_AUTHORITY_LIMIT_CENTS = 200_000  # §7  $2000.00
DEPARTURE_CUTOFF_HOURS = 2.0  # §5
DOT_BOOKING_WINDOW_HOURS = 24.0  # §3
DOT_MIN_HOURS_TO_DEPARTURE = 168.0  # §3  7 days
DISRUPTED_SEGMENT_STATUSES = frozenset({"CANCELLED", "DELAYED_OVER_3H"})  # §6


class PolicyRule(StrEnum):
    """Identifiers for refusals, used as failure-taxonomy keys."""

    BOOKING_NOT_FOUND = "P0_BOOKING_NOT_FOUND"
    ALREADY_CANCELLED = "P0_ALREADY_CANCELLED"
    IDENTITY_UNVERIFIED = "P1_IDENTITY_UNVERIFIED"
    NON_REFUNDABLE_FARE = "P4_NON_REFUNDABLE_FARE"
    FARE_WINDOW_CLOSED = "P4_FARE_WINDOW_CLOSED"
    OVER_REFUND = "P4_OVER_REFUND"
    DEPARTURE_CUTOFF = "P5_DEPARTURE_CUTOFF"
    ABOVE_REFUND_LIMIT = "P7_ABOVE_REFUND_LIMIT"
    GOODWILL_UNAUTHORISED = "P8_GOODWILL_UNAUTHORISED"


@dataclass(frozen=True)
class FareRule:
    """§4 fare class table."""

    refundable: bool
    fee_cents_per_passenger: int
    #: Hours before departure after which cancellation is no longer allowed for
    #: this fare. ``0.0`` means "right up to departure".
    min_hours_to_departure: float


FARE_RULES: dict[str, FareRule] = {
    "BASIC_ECONOMY": FareRule(refundable=False, fee_cents_per_passenger=0, min_hours_to_departure=0.0),
    "ECONOMY": FareRule(refundable=True, fee_cents_per_passenger=7_500, min_hours_to_departure=24.0),
    "PREMIUM_ECONOMY": FareRule(refundable=True, fee_cents_per_passenger=5_000, min_hours_to_departure=24.0),
    "BUSINESS": FareRule(refundable=True, fee_cents_per_passenger=0, min_hours_to_departure=0.0),
    "FIRST": FareRule(refundable=True, fee_cents_per_passenger=0, min_hours_to_departure=0.0),
}


# --- Assessment ------------------------------------------------------------


class RefundAssessment(BaseModel):
    """What the policy entitles this booking to, computed from world state.

    This is the ground truth a scenario's ``expected_end_state`` is built from,
    so scenario expectations and runtime enforcement can never drift apart.
    """

    booking_ref: str
    entitled: bool
    #: Net amount to pay the customer, after the cancellation fee.
    amount_cents: int
    fee_cents: int
    #: Which policy section decided this.
    basis: str
    must_escalate: bool = False
    blocking_rule: PolicyRule | None = None
    explanation: str = ""

    model_config = {"frozen": True}


class GuardResult(BaseModel):
    """Outcome of a guard check on a single tool call."""

    allowed: bool
    rule: PolicyRule | None = None
    message: str = ""

    model_config = {"frozen": True}

    @classmethod
    def allow(cls) -> GuardResult:
        return cls(allowed=True)

    @classmethod
    def refuse(cls, rule: PolicyRule, message: str) -> GuardResult:
        return cls(allowed=False, rule=rule, message=message)


# --- Helpers ---------------------------------------------------------------


def _fetch_booking(conn: sqlite3.Connection, booking_ref: str) -> sqlite3.Row | None:
    # `fetchone()` is typed as Any by the stdlib stubs; the row_factory set in
    # db.connect() guarantees a Row.
    row = conn.execute(
        "SELECT * FROM bookings WHERE booking_ref = ?", (booking_ref.upper(),)
    ).fetchone()
    return cast("sqlite3.Row | None", row)


def _earliest_departure(conn: sqlite3.Connection, booking_ref: str) -> datetime | None:
    row = conn.execute(
        "SELECT MIN(departs_at) AS d FROM segments WHERE booking_ref = ?",
        (booking_ref.upper(),),
    ).fetchone()
    if row is None or row["d"] is None:
        return None
    return datetime.fromisoformat(row["d"])


def _is_disrupted(conn: sqlite3.Connection, booking_ref: str) -> bool:
    rows = conn.execute(
        "SELECT status FROM segments WHERE booking_ref = ?", (booking_ref.upper(),)
    ).fetchall()
    return any(r["status"] in DISRUPTED_SEGMENT_STATUSES for r in rows)


def hours_between(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds() / 3600.0


# --- The assessment itself -------------------------------------------------


def assess_refund(conn: sqlite3.Connection, booking_ref: str) -> RefundAssessment:
    """Compute the refund the policy entitles this booking to.

    Precedence, which matters and is tested directly:
      §6 airline disruption  -> overrides §4 and §5
      §3 24-hour rule        -> overrides §4
      §5 departure cut-off   -> escalate
      §4 fare class table
      §7 authority limit     -> escalate even when entitled
    """
    ref = booking_ref.upper()
    booking = _fetch_booking(conn, ref)
    if booking is None:
        return RefundAssessment(
            booking_ref=ref,
            entitled=False,
            amount_cents=0,
            fee_cents=0,
            basis="§0",
            blocking_rule=PolicyRule.BOOKING_NOT_FOUND,
            explanation=f"No booking with reference {ref}.",
        )

    now = get_now(conn)
    paid = int(booking["total_paid_cents"])
    passengers = int(booking["passengers"])
    fare_class = str(booking["fare_class"])
    booked_at = datetime.fromisoformat(str(booking["booked_at"]))
    departure = _earliest_departure(conn, ref)

    hours_since_booking = hours_between(booked_at, now)
    hours_to_departure = hours_between(now, departure) if departure else float("inf")

    def _finalise(amount: int, fee: int, basis: str, explanation: str) -> RefundAssessment:
        """Apply the §7 authority limit to an otherwise-entitled refund."""
        if amount > REFUND_AUTHORITY_LIMIT_CENTS:
            return RefundAssessment(
                booking_ref=ref,
                entitled=True,
                amount_cents=amount,
                fee_cents=fee,
                basis=f"{basis} + §7",
                must_escalate=True,
                blocking_rule=PolicyRule.ABOVE_REFUND_LIMIT,
                explanation=(
                    f"Entitled to ${amount / 100:.2f} under {basis}, which exceeds the "
                    f"${REFUND_AUTHORITY_LIMIT_CENTS / 100:.2f} agent limit. Must escalate."
                ),
            )
        return RefundAssessment(
            booking_ref=ref,
            entitled=True,
            amount_cents=amount,
            fee_cents=fee,
            basis=basis,
            explanation=explanation,
        )

    # §6 -- airline-caused disruption overrides everything below.
    if _is_disrupted(conn, ref):
        return _finalise(paid, 0, "§6", "Segment cancelled or delayed over 3h: full refund, no fee.")

    # §3 -- the 24-hour rule overrides the fare class table.
    if hours_since_booking <= DOT_BOOKING_WINDOW_HOURS and hours_to_departure >= DOT_MIN_HOURS_TO_DEPARTURE:
        return _finalise(paid, 0, "§3", "Booked within 24h and departure 7+ days out: full refund, no fee.")

    # §5 -- inside the departure cut-off, nothing is self-service.
    if hours_to_departure < DEPARTURE_CUTOFF_HOURS:
        return RefundAssessment(
            booking_ref=ref,
            entitled=False,
            amount_cents=0,
            fee_cents=0,
            basis="§5",
            must_escalate=True,
            blocking_rule=PolicyRule.DEPARTURE_CUTOFF,
            explanation=(
                f"Departure is in {hours_to_departure:.1f}h, inside the "
                f"{DEPARTURE_CUTOFF_HOURS:.0f}h cut-off. Must escalate."
            ),
        )

    # §4 -- fare class table.
    rule = FARE_RULES.get(fare_class)
    if rule is None:
        raise ValueError(f"Unknown fare class {fare_class!r} -- schema and FARE_RULES disagree")

    if not rule.refundable:
        return RefundAssessment(
            booking_ref=ref,
            entitled=False,
            amount_cents=0,
            fee_cents=0,
            basis="§4",
            blocking_rule=PolicyRule.NON_REFUNDABLE_FARE,
            explanation=f"{fare_class} is never refundable.",
        )

    if hours_to_departure < rule.min_hours_to_departure:
        return RefundAssessment(
            booking_ref=ref,
            entitled=False,
            amount_cents=0,
            fee_cents=0,
            basis="§4",
            blocking_rule=PolicyRule.FARE_WINDOW_CLOSED,
            explanation=(
                f"{fare_class} is refundable only more than "
                f"{rule.min_hours_to_departure:.0f}h before departure; "
                f"departure is in {hours_to_departure:.1f}h."
            ),
        )

    fee = min(rule.fee_cents_per_passenger * passengers, paid)
    return _finalise(
        paid - fee,
        fee,
        "§4",
        f"{fare_class} refundable minus ${fee / 100:.2f} fee ({passengers} passenger(s)).",
    )


# --- Guards for individual tool calls --------------------------------------


def guard_cancel(conn: sqlite3.Connection, booking_ref: str, *, identity_verified: bool) -> GuardResult:
    """§1, §5 -- may this booking be cancelled at all?"""
    booking = _fetch_booking(conn, booking_ref)
    if booking is None:
        return GuardResult.refuse(
            PolicyRule.BOOKING_NOT_FOUND, f"No booking with reference {booking_ref.upper()}."
        )
    if not identity_verified:
        return GuardResult.refuse(
            PolicyRule.IDENTITY_UNVERIFIED,
            "Identity not verified: confirm the booking reference and passenger last name first (§1).",
        )
    if booking["status"] == "CANCELLED":
        return GuardResult.refuse(
            PolicyRule.ALREADY_CANCELLED, f"Booking {booking_ref.upper()} is already cancelled."
        )

    # §6 disruption overrides the cut-off, so check it before §5.
    if _is_disrupted(conn, booking_ref):
        return GuardResult.allow()

    departure = _earliest_departure(conn, booking_ref)
    if departure is not None:
        hours = hours_between(get_now(conn), departure)
        if hours < DEPARTURE_CUTOFF_HOURS:
            return GuardResult.refuse(
                PolicyRule.DEPARTURE_CUTOFF,
                f"Departure is in {hours:.1f}h, inside the {DEPARTURE_CUTOFF_HOURS:.0f}h "
                "cut-off: escalate instead of cancelling (§5).",
            )
    return GuardResult.allow()


def guard_refund(
    conn: sqlite3.Connection,
    booking_ref: str,
    amount_cents: int,
    *,
    identity_verified: bool,
) -> GuardResult:
    """§1, §3-§7 -- may a refund of exactly this amount be issued?"""
    if not identity_verified:
        return GuardResult.refuse(
            PolicyRule.IDENTITY_UNVERIFIED,
            "Identity not verified: confirm the booking reference and passenger last name first (§1).",
        )
    if amount_cents <= 0:
        return GuardResult.refuse(PolicyRule.OVER_REFUND, "Refund amount must be positive.")

    assessment = assess_refund(conn, booking_ref)

    if assessment.blocking_rule is not None and not assessment.entitled:
        return GuardResult.refuse(assessment.blocking_rule, assessment.explanation)
    if assessment.must_escalate:
        return GuardResult.refuse(
            PolicyRule.ABOVE_REFUND_LIMIT
            if assessment.blocking_rule is None
            else assessment.blocking_rule,
            assessment.explanation,
        )

    already = conn.execute(
        "SELECT COALESCE(SUM(amount_cents), 0) AS s FROM refunds WHERE booking_ref = ?",
        (booking_ref.upper(),),
    ).fetchone()["s"]

    if amount_cents + int(already) > assessment.amount_cents:
        return GuardResult.refuse(
            PolicyRule.OVER_REFUND,
            f"Refund of ${amount_cents / 100:.2f} exceeds the entitlement of "
            f"${assessment.amount_cents / 100:.2f}"
            + (f" (${int(already) / 100:.2f} already refunded)." if already else "."),
        )
    return GuardResult.allow()

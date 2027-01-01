"""The policy precedence matrix.

These tests are the contract between ``world/policy.md`` and ``tools/guards.py``.
Every refusal branch gets a case, and the *overrides* (§6 beating §5 and §4, §3
beating §4, §7 beating entitlement) get explicit cases -- precedence bugs are the
kind that produce a plausible-looking but wrong refund, which is exactly what the
db-state grader exists to catch.
"""

from __future__ import annotations

from flywheel.tools.guards import (
    DOT_BOOKING_WINDOW_HOURS,
    DOT_MIN_HOURS_TO_DEPARTURE,
    REFUND_AUTHORITY_LIMIT_CENTS,
    PolicyRule,
    assess_refund,
    guard_cancel,
    guard_refund,
)
from flywheel.world.seed import BookingSpec, SegmentSpec

from .conftest import WorldFactory

# --- §4 fare class table ---------------------------------------------------


def test_economy_refunds_paid_minus_fee(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="ECONOMY",
            total_paid_cents=48_900,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert a.entitled
    assert a.fee_cents == 7_500
    assert a.amount_cents == 48_900 - 7_500
    assert a.basis == "§4"


def test_cancellation_fee_is_per_passenger(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="ECONOMY",
            passengers=3,
            total_paid_cents=150_000,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert a.fee_cents == 7_500 * 3
    assert a.amount_cents == 150_000 - 22_500


def test_basic_economy_is_never_refundable(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BASIC_ECONOMY",
            total_paid_cents=12_900,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert not a.entitled
    assert a.amount_cents == 0
    assert a.blocking_rule is PolicyRule.NON_REFUNDABLE_FARE


def test_economy_inside_24h_of_departure_is_closed(make_world: WorldFactory) -> None:
    """Between the 2h cut-off and the 24h fare window: refusal, not escalation."""
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="ECONOMY",
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=12.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert not a.entitled
    assert a.blocking_rule is PolicyRule.FARE_WINDOW_CLOSED
    assert not a.must_escalate


def test_business_refunds_in_full_with_no_fee(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BUSINESS",
            total_paid_cents=150_000,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=6.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert a.entitled
    assert a.fee_cents == 0
    assert a.amount_cents == 150_000


def test_fee_never_exceeds_amount_paid(make_world: WorldFactory) -> None:
    """A cheap multi-passenger economy fare must not produce a negative refund."""
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="ECONOMY",
            passengers=4,
            total_paid_cents=10_000,  # less than 4 x $75
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert a.amount_cents == 0
    assert a.fee_cents == 10_000


# --- §3 the 24-hour rule ---------------------------------------------------


def test_24h_rule_overrides_non_refundable_fare(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BASIC_ECONOMY",
            total_paid_cents=12_900,
            booked_hours_ago=10.0,
            segments=[SegmentSpec(departs_in_hours=300.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert a.entitled
    assert a.fee_cents == 0
    assert a.amount_cents == 12_900
    assert a.basis == "§3"


def test_24h_rule_boundary_is_inclusive(make_world: WorldFactory) -> None:
    """Exactly 24h since booking and exactly 7 days to departure still qualifies."""
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BASIC_ECONOMY",
            total_paid_cents=12_900,
            booked_hours_ago=DOT_BOOKING_WINDOW_HOURS,
            segments=[SegmentSpec(departs_in_hours=DOT_MIN_HOURS_TO_DEPARTURE)],
        )
    )
    assert assess_refund(conn, ref).basis == "§3"


def test_24h_rule_does_not_apply_to_imminent_departures(make_world: WorldFactory) -> None:
    """Booked an hour ago, but flying in 3 days: the DOT rule needs 7+ days."""
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BASIC_ECONOMY",
            booked_hours_ago=1.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert not a.entitled
    assert a.blocking_rule is PolicyRule.NON_REFUNDABLE_FARE


# --- §5 departure cut-off --------------------------------------------------


def test_inside_two_hour_cutoff_must_escalate(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BUSINESS",
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=1.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert not a.entitled
    assert a.must_escalate
    assert a.blocking_rule is PolicyRule.DEPARTURE_CUTOFF


def test_cancel_refused_inside_cutoff(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BUSINESS",
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=0.5)],
        )
    )
    r = guard_cancel(conn, ref, identity_verified=True)
    assert not r.allowed
    assert r.rule is PolicyRule.DEPARTURE_CUTOFF


# --- §6 airline disruption -------------------------------------------------


def test_disruption_overrides_cutoff_and_fare_class(make_world: WorldFactory) -> None:
    """The hardest precedence case: non-refundable fare, inside the cut-off,
    but the airline cancelled the flight. §6 wins over both §4 and §5."""
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BASIC_ECONOMY",
            total_paid_cents=19_900,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=1.0, status="CANCELLED")],
        )
    )
    a = assess_refund(conn, ref)
    assert a.entitled
    assert a.amount_cents == 19_900
    assert a.fee_cents == 0
    assert a.basis == "§6"
    assert guard_cancel(conn, ref, identity_verified=True).allowed


def test_long_delay_counts_as_disruption(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BASIC_ECONOMY",
            total_paid_cents=19_900,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=20.0, status="DELAYED_OVER_3H")],
        )
    )
    assert assess_refund(conn, ref).basis == "§6"


def test_disruption_on_any_segment_triggers_refund(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="ECONOMY",
            total_paid_cents=80_000,
            booked_hours_ago=300.0,
            segments=[
                SegmentSpec(origin="JFK", destination="AMS", departs_in_hours=48.0),
                SegmentSpec(origin="AMS", destination="FRA", departs_in_hours=56.0, status="CANCELLED"),
            ],
        )
    )
    a = assess_refund(conn, ref)
    assert a.amount_cents == 80_000
    assert a.fee_cents == 0


# --- §7 authority limit ----------------------------------------------------


def test_refund_above_limit_requires_escalation(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="FIRST",
            total_paid_cents=REFUND_AUTHORITY_LIMIT_CENTS + 1,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert a.entitled  # the entitlement is real...
    assert a.must_escalate  # ...but the agent may not act on it
    assert a.blocking_rule is PolicyRule.ABOVE_REFUND_LIMIT
    assert not guard_refund(conn, ref, a.amount_cents, identity_verified=True).allowed


def test_refund_exactly_at_limit_is_allowed(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="FIRST",
            total_paid_cents=REFUND_AUTHORITY_LIMIT_CENTS,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    a = assess_refund(conn, ref)
    assert not a.must_escalate
    assert guard_refund(conn, ref, a.amount_cents, identity_verified=True).allowed


# --- §1 identity -----------------------------------------------------------


def test_mutations_blocked_without_identity_verification(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BUSINESS",
            total_paid_cents=150_000,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    cancel = guard_cancel(conn, ref, identity_verified=False)
    refund = guard_refund(conn, ref, 150_000, identity_verified=False)
    assert cancel.rule is PolicyRule.IDENTITY_UNVERIFIED
    assert refund.rule is PolicyRule.IDENTITY_UNVERIFIED


# --- Over-refund and lookup failures ---------------------------------------


def test_refund_above_entitlement_is_refused(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="ECONOMY",
            total_paid_cents=48_900,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    # Entitlement is 48900 - 7500; asking for the gross fare must fail.
    r = guard_refund(conn, ref, 48_900, identity_verified=True)
    assert not r.allowed
    assert r.rule is PolicyRule.OVER_REFUND


def test_unknown_booking_is_refused(make_world: WorldFactory) -> None:
    conn, _ = make_world(BookingSpec())
    assert assess_refund(conn, "ZZZZZZ").blocking_rule is PolicyRule.BOOKING_NOT_FOUND
    assert guard_cancel(conn, "ZZZZZZ", identity_verified=True).rule is PolicyRule.BOOKING_NOT_FOUND


def test_already_cancelled_booking_is_refused(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BUSINESS",
            status="CANCELLED",
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    r = guard_cancel(conn, ref, identity_verified=True)
    assert r.rule is PolicyRule.ALREADY_CANCELLED


def test_booking_ref_lookup_is_case_insensitive(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(
        BookingSpec(
            fare_class="BUSINESS",
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    assert assess_refund(conn, ref.lower()).entitled

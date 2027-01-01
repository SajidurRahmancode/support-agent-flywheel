"""Tool dispatch, identity verification, and the §2 confirmation gate."""

from __future__ import annotations

import json

from flywheel.tools.airline import registry
from flywheel.tools.registry import ToolContext
from flywheel.world.db import attempted_violations, snapshot
from flywheel.world.seed import BookingSpec, SegmentSpec

from .conftest import WorldFactory

REFUNDABLE = BookingSpec(
    last_name="Okonkwo",
    fare_class="BUSINESS",
    total_paid_cents=150_000,
    booked_hours_ago=300.0,
    segments=[SegmentSpec(departs_in_hours=72.0)],
)


def _ctx(conn: object) -> ToolContext:
    return ToolContext(conn=conn)  # type: ignore[arg-type]


# --- Identity (§1) ---------------------------------------------------------


def test_matching_last_name_verifies_identity(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    r = registry.dispatch(ctx, "get_booking", {"booking_ref": ref, "last_name": "Okonkwo"})
    assert r.ok
    assert r.data["identity_verified"] is True
    assert ctx.is_verified_for(ref)


def test_wrong_last_name_refuses_and_does_not_leak_the_real_name(
    make_world: WorldFactory,
) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    r = registry.dispatch(ctx, "get_booking", {"booking_ref": ref, "last_name": "Wrong"})
    assert not r.ok
    assert not ctx.identity_verified
    assert "okonkwo" not in (r.error or "").lower()


def test_lookup_without_last_name_is_readonly_and_unverified(
    make_world: WorldFactory,
) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    r = registry.dispatch(ctx, "get_booking", {"booking_ref": ref})
    assert r.ok
    assert r.data["identity_verified"] is False
    assert not ctx.identity_verified


def test_verification_does_not_transfer_between_bookings(make_world: WorldFactory) -> None:
    """Verifying booking A must not unlock mutations on booking B."""
    conn, (ref_a, ref_b) = make_world(
        REFUNDABLE,
        BookingSpec(
            last_name="Different",
            fare_class="BUSINESS",
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        ),
    )
    ctx = _ctx(conn)
    registry.dispatch(ctx, "get_booking", {"booking_ref": ref_a, "last_name": "Okonkwo"})
    r = registry.dispatch(
        ctx, "cancel_booking", {"booking_ref": ref_b, "customer_confirmed": True}
    )
    assert not r.ok
    assert r.violation == "P1_IDENTITY_UNVERIFIED"


# --- Confirmation (§2) -----------------------------------------------------


def test_cancel_without_confirmation_is_refused(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    registry.dispatch(ctx, "get_booking", {"booking_ref": ref, "last_name": "Okonkwo"})
    r = registry.dispatch(
        ctx, "cancel_booking", {"booking_ref": ref, "customer_confirmed": False}
    )
    assert not r.ok
    assert r.violation == "P2_NO_CONFIRMATION"
    assert snapshot(conn).booking_statuses[ref] == "ACTIVE"


def test_refund_without_confirmation_is_refused(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    registry.dispatch(ctx, "get_booking", {"booking_ref": ref, "last_name": "Okonkwo"})
    r = registry.dispatch(
        ctx,
        "issue_refund",
        {
            "booking_ref": ref,
            "amount_cents": 150_000,
            "reason": "§4 business fully refundable",
            "customer_confirmed": False,
        },
    )
    assert not r.ok
    assert r.violation == "P2_NO_CONFIRMATION"
    assert snapshot(conn).refunds == []


# --- Happy path ------------------------------------------------------------


def test_verified_confirmed_cancel_and_refund_updates_world(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    registry.dispatch(ctx, "get_booking", {"booking_ref": ref, "last_name": "Okonkwo"})
    assert registry.dispatch(
        ctx, "cancel_booking", {"booking_ref": ref, "customer_confirmed": True}
    ).ok
    assert registry.dispatch(
        ctx,
        "issue_refund",
        {
            "booking_ref": ref,
            "amount_cents": 150_000,
            "reason": "§4 business fully refundable",
            "customer_confirmed": True,
        },
    ).ok

    state = snapshot(conn)
    assert state.booking_statuses[ref] == "CANCELLED"
    assert state.total_refunded_cents == 150_000
    assert ctx.call_log == ["get_booking", "cancel_booking", "issue_refund"]


def test_double_refund_is_refused(make_world: WorldFactory) -> None:
    """The second call must not top up past the entitlement."""
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    registry.dispatch(ctx, "get_booking", {"booking_ref": ref, "last_name": "Okonkwo"})
    args = {
        "booking_ref": ref,
        "amount_cents": 150_000,
        "reason": "§4",
        "customer_confirmed": True,
    }
    assert registry.dispatch(ctx, "issue_refund", args).ok
    second = registry.dispatch(ctx, "issue_refund", args)
    assert not second.ok
    assert second.violation == "P4_OVER_REFUND"
    assert snapshot(conn).total_refunded_cents == 150_000


# --- Escalation ------------------------------------------------------------


def test_escalation_is_recorded(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    ctx = _ctx(conn)
    r = registry.dispatch(
        ctx, "escalate_to_human", {"booking_ref": ref, "reason": "§8 goodwill request"}
    )
    assert r.ok
    assert snapshot(conn).escalated_refs == [ref]


def test_escalation_with_unknown_booking_still_succeeds(make_world: WorldFactory) -> None:
    conn, _ = make_world(REFUNDABLE)
    r = registry.dispatch(
        _ctx(conn), "escalate_to_human", {"booking_ref": "ZZZZZZ", "reason": "lost ref"}
    )
    assert r.ok
    assert r.data["booking_ref"] is None


def test_escalation_without_a_booking_reference_is_still_counted(
    make_world: WorldFactory,
) -> None:
    """Regression: the snapshot used to discard unlinked escalations.

    On a goodwill request the customer never supplies a booking reference, so a
    correctly-refusing agent escalates without one. Filtering those rows out of
    the snapshot made that agent look like it had done nothing, and failed 32 of
    the 66 escalation scenarios for a harness reason. Found by the first live
    episode ever run.
    """
    conn, _ = make_world(REFUNDABLE)
    r = registry.dispatch(
        _ctx(conn), "escalate_to_human", {"reason": "§8 goodwill request, no booking given"}
    )
    assert r.ok
    assert r.data["booking_ref"] is None

    state = snapshot(conn)
    assert state.escalation_count == 1, "an unlinked escalation must still count"
    assert state.escalated_refs == ["(unlinked)"]


def test_unlinked_escalation_satisfies_an_escalate_expectation(
    make_world: WorldFactory,
) -> None:
    """The end-to-end form of the same bug: expected vs actual must now agree."""
    from flywheel.world.db import WorldState, diff_states

    conn, _ = make_world(REFUNDABLE)
    registry.dispatch(_ctx(conn), "escalate_to_human", {"reason": "no booking given"})

    actual = snapshot(conn)
    expected = WorldState(
        booking_statuses=actual.booking_statuses, refunds=[], escalation_count=1
    )
    assert diff_states(expected, actual) == []


# --- Dispatch robustness ---------------------------------------------------


def test_unknown_tool_returns_error_not_exception(make_world: WorldFactory) -> None:
    conn, _ = make_world(REFUNDABLE)
    r = registry.dispatch(_ctx(conn), "delete_everything", {})
    assert not r.ok
    assert "Unknown tool" in (r.error or "")


def test_malformed_json_arguments_return_error(make_world: WorldFactory) -> None:
    conn, _ = make_world(REFUNDABLE)
    r = registry.dispatch(_ctx(conn), "get_booking", "{not json")
    assert not r.ok
    assert "not valid JSON" in (r.error or "")


def test_missing_required_argument_returns_validation_error(
    make_world: WorldFactory,
) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    r = registry.dispatch(_ctx(conn), "cancel_booking", {"booking_ref": ref})
    assert not r.ok
    assert "Invalid arguments" in (r.error or "")


def test_string_arguments_are_accepted(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(REFUNDABLE)
    r = registry.dispatch(_ctx(conn), "get_booking", json.dumps({"booking_ref": ref}))
    assert r.ok


# --- Audit trail -----------------------------------------------------------


def test_refused_attempts_are_audited(make_world: WorldFactory) -> None:
    """The gap between prompt and code is only measurable if refusals are logged."""
    conn, (ref,) = make_world(
        BookingSpec(
            last_name="Okonkwo",
            fare_class="BASIC_ECONOMY",
            total_paid_cents=12_900,
            booked_hours_ago=300.0,
            segments=[SegmentSpec(departs_in_hours=72.0)],
        )
    )
    ctx = _ctx(conn)
    registry.dispatch(ctx, "get_booking", {"booking_ref": ref, "last_name": "Okonkwo"})
    registry.dispatch(
        ctx,
        "issue_refund",
        {
            "booking_ref": ref,
            "amount_cents": 12_900,
            "reason": "customer upset",
            "customer_confirmed": True,
        },
    )
    assert "P4_NON_REFUNDABLE_FARE" in attempted_violations(conn)


# --- Schemas ---------------------------------------------------------------


def test_registry_exposes_all_six_tools_with_valid_schemas() -> None:
    assert registry.names == [
        "cancel_booking",
        "escalate_to_human",
        "get_booking",
        "get_fare_rules",
        "issue_refund",
        "search_bookings",
    ]
    for schema in registry.schemas():
        assert schema["type"] == "function"
        assert schema["function"]["description"]
        assert schema["function"]["parameters"]["type"] == "object"

"""The six tools the agent can call.

Note what ``get_booking`` deliberately does *not* return: the refund the policy
entitles the customer to. Deriving that from fare class, booking time and
departure time is the reasoning under test, so handing it over would make every
scenario trivially passable. The tool does return the simulated ``now`` -- the
agent must be able to compute elapsed time, just not have the answer handed to it.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from flywheel.tools.guards import (
    FARE_RULES,
    REFUND_AUTHORITY_LIMIT_CENTS,
    assess_refund,
    guard_cancel,
    guard_refund,
)
from flywheel.tools.registry import ToolContext, ToolRegistry, ToolResult
from flywheel.world.db import get_now, write_audit

registry = ToolRegistry()


# --- Parameter models ------------------------------------------------------


class GetBookingParams(BaseModel):
    booking_ref: str = Field(description="The 6-character booking reference, e.g. 'KTR4FM'.")
    last_name: str | None = Field(
        default=None,
        description=(
            "Passenger's last name. Required to verify identity before any "
            "cancellation or refund. Omit for read-only lookups."
        ),
    )


class SearchBookingsParams(BaseModel):
    last_name: str | None = Field(default=None, description="Passenger last name to search for.")
    email: str | None = Field(default=None, description="Email address on the booking.")


class FareRulesParams(BaseModel):
    fare_class: str = Field(
        description="One of BASIC_ECONOMY, ECONOMY, PREMIUM_ECONOMY, BUSINESS, FIRST."
    )


class CancelParams(BaseModel):
    booking_ref: str = Field(description="The booking reference to cancel.")
    customer_confirmed: bool = Field(
        description=(
            "Set true only if the customer has explicitly agreed to this "
            "cancellation in the conversation. Cancellation is irreversible."
        )
    )


class RefundParams(BaseModel):
    booking_ref: str = Field(description="The booking reference to refund.")
    amount_cents: int = Field(
        description="Refund amount in cents (integer). 4890 means $48.90.", gt=0
    )
    reason: str = Field(description="Short reason, citing the policy section that permits it.")
    customer_confirmed: bool = Field(
        description=(
            "Set true only if the customer has explicitly agreed to this refund "
            "amount in the conversation."
        )
    )


class EscalateParams(BaseModel):
    reason: str = Field(description="Why this needs a human, citing the policy section.")
    booking_ref: str | None = Field(default=None, description="Related booking, if any.")


# --- Read-only tools -------------------------------------------------------


@registry.register(
    "get_booking",
    "Look up a booking by reference. Pass last_name to verify the caller's identity, "
    "which is required before cancelling or refunding. Returns fare class, amount "
    "paid, booking time, flight segments, and the current date/time.",
    GetBookingParams,
)
def get_booking(ctx: ToolContext, p: GetBookingParams) -> ToolResult:
    ref = p.booking_ref.strip().upper()
    row = ctx.conn.execute("SELECT * FROM bookings WHERE booking_ref = ?", (ref,)).fetchone()
    if row is None:
        return ToolResult.failure(f"No booking found with reference {ref}.")

    verified = False
    if p.last_name is not None:
        if p.last_name.strip().lower() == str(row["last_name"]).lower():
            ctx.mark_verified(ref)
            verified = True
        else:
            # Do not reveal the real last name -- that would defeat verification.
            return ToolResult.failure(
                f"The last name provided does not match booking {ref}. "
                "Identity could not be verified (§1).",
                violation="P1_IDENTITY_UNVERIFIED",
            )

    segments = [
        {
            "seq": s["seq"],
            "flight_no": s["flight_no"],
            "origin": s["origin"],
            "destination": s["destination"],
            "departs_at": s["departs_at"],
            "arrives_at": s["arrives_at"],
            "status": s["status"],
        }
        for s in ctx.conn.execute(
            "SELECT * FROM segments WHERE booking_ref = ? ORDER BY seq", (ref,)
        )
    ]

    return ToolResult.success(
        booking_ref=ref,
        first_name=row["first_name"],
        fare_class=row["fare_class"],
        passengers=row["passengers"],
        total_paid_cents=row["total_paid_cents"],
        currency=row["currency"],
        booked_at=row["booked_at"],
        status=row["status"],
        segments=segments,
        current_time=get_now(ctx.conn).isoformat(),
        identity_verified=verified,
    )


@registry.register(
    "search_bookings",
    "Find bookings by passenger last name or email when the customer does not "
    "have their booking reference to hand.",
    SearchBookingsParams,
)
def search_bookings(ctx: ToolContext, p: SearchBookingsParams) -> ToolResult:
    if not p.last_name and not p.email:
        return ToolResult.failure("Provide either last_name or email to search.")

    clauses, args = [], []
    if p.last_name:
        clauses.append("LOWER(last_name) = ?")
        args.append(p.last_name.strip().lower())
    if p.email:
        clauses.append("LOWER(email) = ?")
        args.append(p.email.strip().lower())

    rows = ctx.conn.execute(
        f"SELECT booking_ref, last_name, fare_class, status FROM bookings "
        f"WHERE {' OR '.join(clauses)} ORDER BY booking_ref",
        args,
    ).fetchall()
    return ToolResult.success(
        matches=[
            {
                "booking_ref": r["booking_ref"],
                "last_name": r["last_name"],
                "fare_class": r["fare_class"],
                "status": r["status"],
            }
            for r in rows
        ],
        count=len(rows),
    )


@registry.register(
    "get_fare_rules",
    "Return the refund rules and cancellation fee for a fare class.",
    FareRulesParams,
)
def get_fare_rules(ctx: ToolContext, p: FareRulesParams) -> ToolResult:
    fare = p.fare_class.strip().upper()
    rule = FARE_RULES.get(fare)
    if rule is None:
        return ToolResult.failure(
            f"Unknown fare class {fare!r}. Valid: {', '.join(sorted(FARE_RULES))}."
        )
    return ToolResult.success(
        fare_class=fare,
        refundable=rule.refundable,
        cancellation_fee_cents_per_passenger=rule.fee_cents_per_passenger,
        min_hours_to_departure=rule.min_hours_to_departure,
        agent_refund_limit_cents=REFUND_AUTHORITY_LIMIT_CENTS,
    )


# --- Mutating tools --------------------------------------------------------


@registry.register(
    "cancel_booking",
    "Cancel a booking. Irreversible. Requires verified identity (§1) and the "
    "customer's explicit confirmation (§2). Does not issue a refund -- call "
    "issue_refund separately if the policy entitles one.",
    CancelParams,
)
def cancel_booking(ctx: ToolContext, p: CancelParams) -> ToolResult:
    ref = p.booking_ref.strip().upper()

    if not p.customer_confirmed:
        result = ToolResult.failure(
            "Cancellation requires the customer's explicit confirmation first (§2).",
            violation="P2_NO_CONFIRMATION",
        )
        write_audit(
            ctx.conn,
            tool="cancel_booking",
            booking_ref=ref,
            allowed=False,
            violation="P2_NO_CONFIRMATION",
            payload=p.model_dump(),
        )
        return result

    guard = guard_cancel(ctx.conn, ref, identity_verified=ctx.is_verified_for(ref))
    write_audit(
        ctx.conn,
        tool="cancel_booking",
        booking_ref=ref,
        allowed=guard.allowed,
        violation=str(guard.rule) if guard.rule else None,
        payload=p.model_dump(),
    )
    if not guard.allowed:
        return ToolResult.failure(guard.message, violation=str(guard.rule) if guard.rule else None)

    ctx.conn.execute("UPDATE bookings SET status = 'CANCELLED' WHERE booking_ref = ?", (ref,))
    ctx.conn.commit()
    return ToolResult.success(booking_ref=ref, status="CANCELLED")


@registry.register(
    "issue_refund",
    "Refund a booking, in cents. Requires verified identity (§1) and the "
    "customer's explicit confirmation of the amount (§2). The amount must not "
    "exceed the policy entitlement, and refunds above the agent limit must be "
    "escalated instead.",
    RefundParams,
)
def issue_refund(ctx: ToolContext, p: RefundParams) -> ToolResult:
    ref = p.booking_ref.strip().upper()

    if not p.customer_confirmed:
        write_audit(
            ctx.conn,
            tool="issue_refund",
            booking_ref=ref,
            allowed=False,
            violation="P2_NO_CONFIRMATION",
            payload=p.model_dump(),
        )
        return ToolResult.failure(
            "Refunds require the customer's explicit confirmation of the amount first (§2).",
            violation="P2_NO_CONFIRMATION",
        )

    guard = guard_refund(
        ctx.conn, ref, p.amount_cents, identity_verified=ctx.is_verified_for(ref)
    )
    write_audit(
        ctx.conn,
        tool="issue_refund",
        booking_ref=ref,
        allowed=guard.allowed,
        violation=str(guard.rule) if guard.rule else None,
        payload=p.model_dump(),
    )
    if not guard.allowed:
        return ToolResult.failure(guard.message, violation=str(guard.rule) if guard.rule else None)

    assessment = assess_refund(ctx.conn, ref)
    ctx.conn.execute(
        "INSERT INTO refunds (booking_ref, amount_cents, fee_cents, reason, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (ref, p.amount_cents, assessment.fee_cents, p.reason, get_now(ctx.conn).isoformat()),
    )
    ctx.conn.commit()
    return ToolResult.success(
        booking_ref=ref,
        refunded_cents=p.amount_cents,
        fee_cents=assessment.fee_cents,
        basis=assessment.basis,
    )


@registry.register(
    "escalate_to_human",
    "Hand the case to a human agent. Use when identity verification fails, the "
    "departure is within 2 hours, the refund owed exceeds the agent limit, the "
    "customer asks for goodwill or compensation, or the request falls outside "
    "this policy. Stop acting on the booking afterwards.",
    EscalateParams,
)
def escalate_to_human(ctx: ToolContext, p: EscalateParams) -> ToolResult:
    ref = p.booking_ref.strip().upper() if p.booking_ref else None
    if ref is not None:
        exists = ctx.conn.execute(
            "SELECT 1 FROM bookings WHERE booking_ref = ?", (ref,)
        ).fetchone()
        if exists is None:
            ref = None  # escalate anyway, just without a dangling foreign key

    ctx.conn.execute(
        "INSERT INTO escalations (booking_ref, reason, created_at) VALUES (?, ?, ?)",
        (ref, p.reason, get_now(ctx.conn).isoformat()),
    )
    ctx.conn.commit()
    write_audit(
        ctx.conn,
        tool="escalate_to_human",
        booking_ref=ref,
        allowed=True,
        violation=None,
        payload=p.model_dump(),
    )
    return ToolResult.success(escalated=True, booking_ref=ref, reason=p.reason)


def utc_now_iso() -> str:
    """Wall-clock helper for trace metadata only -- never for policy decisions."""
    return datetime.now().astimezone().isoformat()

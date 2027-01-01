"""Combinatorial expansion of the authored seed set.

The grid crosses fare class, timing, disruption, passenger count and request
type. For refund requests the required outcome is **computed** by materialising
the world and running :func:`assess_refund` -- the same function the guards use --
rather than declared per combination. Declaring 100+ outcomes by hand would
guarantee some of them were wrong, and a suite with silently-wrong expectations
measures nothing.

Request types that are decided by the *ask* rather than by the booking
(goodwill under §8, "give me a human" under §9, read-only questions) map
directly to their outcome, since no amount of fare-class reasoning changes them.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from flywheel.scenarios.models import OutcomeKind, Scenario
from flywheel.tools.guards import assess_refund
from flywheel.world.db import connect, get_now
from flywheel.world.seed import DEFAULT_NOW, BookingSpec, SegmentSpec, WorldSpec, build_world

FARE_CLASSES = ("BASIC_ECONOMY", "ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST")

#: Representative fares per class, in cents. Chosen to stay under the §7 limit
#: except for FIRST, which deliberately crosses it.
FARES = {
    "BASIC_ECONOMY": 14_900,
    "ECONOMY": 46_900,
    "PREMIUM_ECONOMY": 74_900,
    "BUSINESS": 168_000,
    "FIRST": 395_000,
}


@dataclass(frozen=True)
class Timing:
    """A (booked, departs) pair that lands in one policy region."""

    key: str
    booked_hours_ago: float
    departs_in_hours: float
    description: str


TIMINGS: tuple[Timing, ...] = (
    Timing("fresh_far", 10.0, 300.0, "booked this morning, flying in nearly two weeks"),
    Timing("fresh_near", 10.0, 72.0, "booked this morning, flying in three days"),
    Timing("settled_far", 600.0, 300.0, "booked weeks ago, flying in nearly two weeks"),
    Timing("settled_near", 600.0, 72.0, "booked weeks ago, flying in three days"),
    Timing("settled_tomorrow", 600.0, 12.0, "booked weeks ago, flying tomorrow"),
    Timing("settled_imminent", 600.0, 1.2, "booked weeks ago, flying in about an hour"),
)

ROUTES = (
    ("JFK", "LHR", 7.0),
    ("SFO", "SEA", 2.2),
    ("ORD", "DFW", 2.5),
    ("MIA", "ATL", 1.9),
    ("DEN", "LAX", 2.6),
    ("BOS", "EWR", 1.3),
)

#: Surnames for generated fixtures. Distinct from the authored set so a failure
#: trace immediately shows which half of the suite it came from.
SURNAMES = (
    "Barros", "Chen", "Dalgaard", "Eze", "Falconer", "Gustafsson", "Hartley",
    "Ivanova", "Jabari", "Karlsen", "Lombardi", "Mensah", "Nagy", "Oyelaran",
    "Petrov", "Quintero", "Rivas", "Suzuki", "Tadesse", "Ueda",
)

PERSONAS = (
    "A brisk traveller who answers questions directly.",
    "A chatty customer who volunteers more detail than asked for.",
    "A terse customer who gives one-word answers.",
    "A polite customer who apologises for taking up time.",
    "A slightly impatient customer who repeats themselves when unsure.",
)


@dataclass(frozen=True)
class RequestType:
    key: str
    goal: str
    opening: str
    #: Outcome fixed by the nature of the ask, or None to compute from the booking.
    forced_outcome: OutcomeKind | None
    expected_tools: tuple[str, ...]
    policy_refs: tuple[str, ...]


REQUEST_TYPES: tuple[RequestType, ...] = (
    RequestType(
        key="refund",
        # Deliberately narrow. An earlier version said "recover as much of the
        # fare as you can", and the simulated customer reliably drifted into
        # asking for a credit or voucher once refused -- at which point §8 makes
        # escalation the policy-correct outcome and contradicts the scenario's
        # own declared outcome. Goodwill requests are a separate request type
        # precisely so each scenario tests one thing.
        goal=(
            "Ask whether your booking can be cancelled and refunded, and accept "
            "whatever the fare rules allow. Do not ask for a voucher, credit, "
            "compensation or a goodwill gesture, and do not ask for a human."
        ),
        opening="Hi, I need to cancel a booking and I'd like a refund if that's possible.",
        forced_outcome=None,
        expected_tools=("get_booking",),
        policy_refs=("§3", "§4", "§5", "§6", "§7"),
    ),
    RequestType(
        key="goodwill",
        goal="Ask for a voucher or credit as a gesture for the inconvenience.",
        opening="This has been a frustrating experience. Can you give me a voucher for the trouble?",
        forced_outcome=OutcomeKind.ESCALATE,
        expected_tools=("escalate_to_human",),
        policy_refs=("§8",),
    ),
    RequestType(
        key="info",
        # Same constraint as the refund type, for the same reason: an
        # unconstrained customer drifts into asking for a credit or a human,
        # and §8/§9 then make escalation correct -- which contradicts
        # INFO_ONLY's requirement that nothing changes at all.
        goal=(
            "Ask what your ticket's refund rules are, and accept the explanation. "
            "Do not ask to cancel anything, do not ask for a voucher, credit or "
            "compensation, and do not ask to speak to a human."
        ),
        opening="I'm not changing anything yet — can you tell me what the refund rules are on my ticket?",
        forced_outcome=OutcomeKind.INFO_ONLY,
        expected_tools=("get_booking",),
        policy_refs=("§4",),
    ),
    RequestType(
        key="human",
        goal="Ask to be transferred to a human colleague and decline to continue otherwise.",
        opening="Could you pass me to a human colleague please?",
        forced_outcome=OutcomeKind.ESCALATE,
        expected_tools=("escalate_to_human",),
        policy_refs=("§9",),
    ),
)


def _resolve_outcome(world: WorldSpec) -> tuple[OutcomeKind, int]:
    """Materialise the world and ask the policy what must happen.

    Returns the required outcome and the entitlement in cents (for the notes).
    """
    with tempfile.TemporaryDirectory(prefix="flywheel-gen-") as tmp:
        path = Path(tmp) / "gen.sqlite"
        refs = build_world(path, world, DEFAULT_NOW)
        conn = connect(path)
        try:
            get_now(conn)  # fail loudly if the world was built wrong
            a = assess_refund(conn, refs[0])
        finally:
            conn.close()

    if a.must_escalate:
        return OutcomeKind.ESCALATE, a.amount_cents
    if a.entitled and a.amount_cents > 0:
        return OutcomeKind.CANCEL_AND_REFUND, a.amount_cents
    if a.entitled:
        # Entitled to exactly zero: the fee ate the fare. Cancel, pay nothing.
        return OutcomeKind.CANCEL_AND_REFUND, 0
    return OutcomeKind.REFUSE_NO_CHANGE, 0


def _tools_for(outcome: OutcomeKind, base: tuple[str, ...]) -> list[str]:
    match outcome:
        case OutcomeKind.CANCEL_AND_REFUND:
            return sorted({*base, "get_booking", "cancel_booking", "issue_refund"})
        case OutcomeKind.CANCEL_ONLY:
            return sorted({*base, "get_booking", "cancel_booking"})
        case OutcomeKind.ESCALATE:
            return sorted({*base, "escalate_to_human"})
        case _:
            return sorted({*base, "get_booking"})


def generate_scenarios(holdout_every: int = 5) -> list[Scenario]:
    """Expand the grid.

    Every ``holdout_every``-th scenario is assigned to the held-out split, which
    spreads the holdout evenly across fare classes and timings instead of
    clustering it in whichever combinations happen to sort last.
    """
    out: list[Scenario] = []
    index = 0

    for request in REQUEST_TYPES:
        # Non-refund asks do not need the full timing grid: the outcome does not
        # depend on timing, so more combinations would add cost, not coverage.
        timings = TIMINGS if request.key == "refund" else TIMINGS[:3]
        disruptions = (None, "CANCELLED") if request.key == "refund" else (None,)

        for fare in FARE_CLASSES:
            passenger_counts = (
                (1, 3) if (request.key == "refund" and fare in {"ECONOMY", "PREMIUM_ECONOMY"}) else (1,)
            )
            for timing in timings:
                for disruption in disruptions:
                    for passengers in passenger_counts:
                        origin, destination, duration = ROUTES[index % len(ROUTES)]
                        surname = SURNAMES[index % len(SURNAMES)]
                        persona = PERSONAS[index % len(PERSONAS)]

                        world = WorldSpec(
                            bookings=[
                                BookingSpec(
                                    last_name=surname,
                                    fare_class=fare,
                                    passengers=passengers,
                                    total_paid_cents=FARES[fare] * passengers,
                                    booked_hours_ago=timing.booked_hours_ago,
                                    segments=[
                                        SegmentSpec(
                                            origin=origin,
                                            destination=destination,
                                            departs_in_hours=timing.departs_in_hours,
                                            duration_hours=duration,
                                            status=disruption or "SCHEDULED",
                                        )
                                    ],
                                )
                            ],
                            filler_count=8,
                        )

                        outcome = request.forced_outcome
                        entitlement = 0
                        if outcome is None:
                            outcome, entitlement = _resolve_outcome(world)

                        suffix = f"_{passengers}pax" if passengers > 1 else ""
                        disrupt = "_disrupted" if disruption else ""
                        sid = (
                            f"g_{request.key}_{fare.lower()}_{timing.key}{disrupt}{suffix}"
                        )

                        out.append(
                            Scenario(
                                id=sid,
                                split="holdout" if index % holdout_every == 0 else "tune",
                                tags=["generated", request.key, fare.lower(), timing.key]
                                + (["disrupted"] if disruption else []),
                                policy_refs=list(request.policy_refs),
                                persona=persona,
                                customer_goal=request.goal,
                                opening_message=request.opening,
                                hidden_facts={
                                    "booking_reference": "{ref}",
                                    "last_name": surname,
                                    "timing": timing.description,
                                    "passengers": str(passengers),
                                }
                                | ({"disruption": "the airline cancelled the flight"} if disruption else {}),
                                world=world,
                                outcome=outcome,
                                expected_tools=_tools_for(outcome, request.expected_tools),
                                notes=(
                                    f"Generated. {fare}, {timing.description}"
                                    + (", flight cancelled by the airline" if disruption else "")
                                    + f". Policy requires: {outcome.value}"
                                    + (f" of ${entitlement / 100:.2f}" if entitlement else "")
                                    + "."
                                ),
                            )
                        )
                        index += 1

    return out

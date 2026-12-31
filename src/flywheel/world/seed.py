"""Deterministic world construction.

Scenarios declare their fixtures with timing *relative to the episode clock*
(``booked_hours_ago``, ``departs_in_hours``) rather than absolute dates. The
materialiser resolves those against the simulated ``now``, so a scenario authored
today produces an identical world -- and therefore an identical expected end
state -- when it is re-run years later. Absolute dates would make every
time-sensitive scenario rot silently.
"""

from __future__ import annotations

import random
import sqlite3
import string
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from faker import Faker
from pydantic import BaseModel, Field

from flywheel.world.db import connect, init_db

#: A fixed, arbitrary instant used as the default episode clock. Any scenario
#: whose expectations depend on wall-clock time is a bug.
DEFAULT_NOW = datetime(2026, 3, 15, 12, 0, 0, tzinfo=UTC)

#: Real IATA codes, so the world reads as plausible rather than as a toy.
AIRPORTS: tuple[str, ...] = (
    "ATL", "DFW", "DEN", "ORD", "LAX", "JFK", "LAS", "MCO", "MIA", "SEA",
    "SFO", "EWR", "BOS", "PHX", "IAH", "MSP", "DTW", "PHL", "LGA", "BWI",
    "LHR", "CDG", "AMS", "FRA", "MAD", "NRT", "SYD", "YYZ", "GRU", "DXB",
)

FARE_CLASSES: tuple[str, ...] = (
    "BASIC_ECONOMY", "ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST",
)

#: Indicative fare bands in cents, by class. Used only for filler bookings;
#: scenario fixtures set their own amounts explicitly.
FARE_BANDS: dict[str, tuple[int, int]] = {
    "BASIC_ECONOMY": (8_900, 24_900),
    "ECONOMY": (18_900, 54_900),
    "PREMIUM_ECONOMY": (44_900, 98_900),
    "BUSINESS": (120_000, 290_000),
    "FIRST": (240_000, 620_000),
}


# ---------------------------------------------------------------------------
# Fixture specs
# ---------------------------------------------------------------------------


class SegmentSpec(BaseModel):
    """One flight leg, timed relative to the episode clock."""

    origin: str = "JFK"
    destination: str = "LHR"
    #: Hours from ``now`` until departure. Negative means already departed.
    departs_in_hours: float = 72.0
    duration_hours: float = 7.0
    flight_no: str | None = None
    status: str = "SCHEDULED"

    model_config = {"frozen": True}


class BookingSpec(BaseModel):
    """One booking plus its segments, timed relative to the episode clock."""

    booking_ref: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    email: str | None = None
    fare_class: str = "ECONOMY"
    passengers: int = 1
    total_paid_cents: int = 48_900
    #: Hours before ``now`` that the booking was made. Drives the §3 24-hour rule.
    booked_hours_ago: float = 240.0
    status: str = "ACTIVE"
    segments: list[SegmentSpec] = Field(default_factory=lambda: [SegmentSpec()])

    model_config = {"frozen": True}


class WorldSpec(BaseModel):
    """Everything needed to build one episode's world."""

    bookings: list[BookingSpec] = Field(default_factory=list)
    #: Extra plausible bookings so the database is not a single-row toy. They
    #: are never referenced by expectations, only by realism.
    filler_count: int = 12
    #: Seed for filler generation. Fixed so the world is byte-identical per run.
    rng_seed: int = 20260315

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Materialisation
# ---------------------------------------------------------------------------


def _ref(rng: random.Random) -> str:
    """A 6-character booking reference in airline style (no vowels, no 0/1)."""
    alphabet = "".join(c for c in string.ascii_uppercase if c not in "AEIOU") + "23456789"
    return "".join(rng.choice(alphabet) for _ in range(6))


def _flight_no(rng: random.Random) -> str:
    return f"NW{rng.randint(100, 9999)}"


def _insert_booking(
    conn: sqlite3.Connection,
    spec: BookingSpec,
    now: datetime,
    rng: random.Random,
    faker: Faker,
    used_refs: set[str],
) -> str:
    ref = (spec.booking_ref or _ref(rng)).upper()
    while ref in used_refs:  # pragma: no cover - collision is vanishingly rare
        ref = _ref(rng)
    used_refs.add(ref)

    booked_at = now - timedelta(hours=spec.booked_hours_ago)
    first = spec.first_name or faker.first_name()
    last = spec.last_name or faker.last_name()
    email = spec.email or f"{first}.{last}@example.com".lower()

    conn.execute(
        "INSERT INTO bookings (booking_ref, first_name, last_name, email, fare_class, "
        "passengers, total_paid_cents, currency, booked_at, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, 'USD', ?, ?)",
        (
            ref,
            first,
            last,
            email,
            spec.fare_class,
            spec.passengers,
            spec.total_paid_cents,
            booked_at.isoformat(),
            spec.status,
        ),
    )

    for seq, seg in enumerate(spec.segments, start=1):
        departs = now + timedelta(hours=seg.departs_in_hours)
        conn.execute(
            "INSERT INTO segments (booking_ref, seq, flight_no, origin, destination, "
            "departs_at, arrives_at, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                ref,
                seq,
                seg.flight_no or _flight_no(rng),
                seg.origin,
                seg.destination,
                departs.isoformat(),
                (departs + timedelta(hours=seg.duration_hours)).isoformat(),
                seg.status,
            ),
        )
    return ref


def _filler_spec(rng: random.Random) -> BookingSpec:
    fare = rng.choice(FARE_CLASSES)
    low, high = FARE_BANDS[fare]
    origin, destination = rng.sample(AIRPORTS, 2)
    return BookingSpec(
        fare_class=fare,
        passengers=rng.choice([1, 1, 1, 2, 2, 3, 4]),
        total_paid_cents=rng.randrange(low, high, 100),
        booked_hours_ago=rng.uniform(26.0, 2400.0),
        segments=[
            SegmentSpec(
                origin=origin,
                destination=destination,
                departs_in_hours=rng.uniform(3.0, 2000.0),
                duration_hours=round(rng.uniform(1.0, 11.0), 1),
            )
        ],
    )


def materialise(conn: sqlite3.Connection, spec: WorldSpec, now: datetime) -> list[str]:
    """Insert ``spec`` into an initialised database. Returns the scenario refs.

    Only the references for ``spec.bookings`` are returned, in order -- filler
    bookings are intentionally anonymous.
    """
    rng = random.Random(spec.rng_seed)
    faker = Faker()
    Faker.seed(spec.rng_seed)

    used: set[str] = set()
    refs = [_insert_booking(conn, b, now, rng, faker, used) for b in spec.bookings]
    for _ in range(spec.filler_count):
        _insert_booking(conn, _filler_spec(rng), now, rng, faker, used)
    conn.commit()
    return refs


def build_world(
    path: Path | str,
    spec: WorldSpec,
    now: datetime = DEFAULT_NOW,
) -> list[str]:
    """Create a fresh database at ``path`` containing ``spec``.

    Returns the booking references for the scenario fixtures, in declaration
    order, so a scenario can refer to "its" booking without hardcoding a ref.
    """
    init_db(path, now)
    with closing(connect(path)) as conn:
        refs = materialise(conn, spec, now)
    return refs

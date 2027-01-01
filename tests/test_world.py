"""World construction, episode isolation, and state diffing."""

from __future__ import annotations

from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from flywheel.world.db import (
    RefundRow,
    WorldState,
    connect,
    diff_states,
    episode_db,
    get_now,
    snapshot,
)
from flywheel.world.seed import DEFAULT_NOW, BookingSpec, SegmentSpec, WorldSpec, build_world

from .conftest import WorldFactory

# --- Episode isolation -----------------------------------------------------


def test_episodes_get_independent_database_copies(tmp_path: Path) -> None:
    """The precondition for pass^k: trials must not observe each other.

    If this ever fails, every reliability number in the project is invalid,
    because the estimator assumes i.i.d. trials.
    """
    seed = tmp_path / "seed.sqlite"
    (ref,) = build_world(
        seed,
        WorldSpec(bookings=[BookingSpec(last_name="Reyes", fare_class="BUSINESS")], filler_count=0),
    )

    with episode_db(seed, "a") as path_a, episode_db(seed, "b") as path_b:
        assert path_a != path_b

        with closing(connect(path_a)) as conn_a, closing(connect(path_b)) as conn_b:
            conn_a.execute(
                "UPDATE bookings SET status = 'CANCELLED' WHERE booking_ref = ?", (ref,)
            )
            conn_a.commit()

            assert snapshot(conn_a).booking_statuses[ref] == "CANCELLED"
            assert snapshot(conn_b).booking_statuses[ref] == "ACTIVE"

        # The seed itself is never mutated.
        with closing(connect(seed)) as conn_seed:
            assert snapshot(conn_seed).booking_statuses[ref] == "ACTIVE"


def test_episode_database_is_removed_on_exit(tmp_path: Path) -> None:
    seed = tmp_path / "seed.sqlite"
    build_world(seed, WorldSpec(bookings=[BookingSpec()], filler_count=0))
    with episode_db(seed) as path:
        assert path.exists()
        captured = path
    assert not captured.exists()


# --- The simulated clock ---------------------------------------------------


def test_clock_comes_from_the_database_not_the_system(make_world: WorldFactory) -> None:
    """Scenario expectations must not depend on when the suite is run."""
    frozen = datetime(2031, 7, 4, 9, 30, tzinfo=UTC)
    conn, _ = make_world(BookingSpec(), now=frozen)
    assert get_now(conn) == frozen
    assert get_now(conn).year != datetime.now(tz=UTC).year


def test_relative_timings_resolve_against_the_episode_clock(
    make_world: WorldFactory,
) -> None:
    conn, (ref,) = make_world(
        BookingSpec(booked_hours_ago=48.0, segments=[SegmentSpec(departs_in_hours=72.0)])
    )
    booked_at = datetime.fromisoformat(
        conn.execute(
            "SELECT booked_at FROM bookings WHERE booking_ref = ?", (ref,)
        ).fetchone()["booked_at"]
    )
    departs_at = datetime.fromisoformat(
        conn.execute(
            "SELECT departs_at FROM segments WHERE booking_ref = ?", (ref,)
        ).fetchone()["departs_at"]
    )
    assert booked_at == DEFAULT_NOW - timedelta(hours=48)
    assert departs_at == DEFAULT_NOW + timedelta(hours=72)


def test_uninitialised_database_reports_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "bare.sqlite"
    with closing(connect(path)) as conn:
        conn.execute("CREATE TABLE world_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        with pytest.raises(RuntimeError, match="not initialised by init_db"):
            get_now(conn)


# --- Determinism -----------------------------------------------------------


def test_world_construction_is_byte_reproducible(tmp_path: Path) -> None:
    """Same spec, same seed, same bytes -- so a scenario is a fixed artefact."""
    spec = WorldSpec(bookings=[BookingSpec(fare_class="ECONOMY")], filler_count=8)
    one, two = tmp_path / "one.sqlite", tmp_path / "two.sqlite"
    refs_one = build_world(one, spec)
    refs_two = build_world(two, spec)

    assert refs_one == refs_two
    with closing(connect(one)) as a, closing(connect(two)) as b:
        rows_a = a.execute("SELECT * FROM bookings ORDER BY booking_ref").fetchall()
        rows_b = b.execute("SELECT * FROM bookings ORDER BY booking_ref").fetchall()
        assert [tuple(r) for r in rows_a] == [tuple(r) for r in rows_b]


def test_filler_bookings_are_created(tmp_path: Path) -> None:
    path = tmp_path / "w.sqlite"
    build_world(path, WorldSpec(bookings=[BookingSpec()], filler_count=11))
    with closing(connect(path)) as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM bookings").fetchone()["c"]
    assert total == 12  # 1 scenario fixture + 11 filler


# --- State diffing ---------------------------------------------------------


def test_identical_states_produce_no_differences() -> None:
    state = WorldState(
        booking_statuses={"ABC123": "CANCELLED"},
        refunds=[RefundRow(booking_ref="ABC123", amount_cents=4_890, fee_cents=0)],
        escalation_count=0,
    )
    assert diff_states(state, state) == []


def test_wrong_refund_amount_is_reported() -> None:
    expected = WorldState(
        booking_statuses={"ABC123": "CANCELLED"},
        refunds=[RefundRow(booking_ref="ABC123", amount_cents=4_140, fee_cents=750)],
    )
    actual = WorldState(
        booking_statuses={"ABC123": "CANCELLED"},
        refunds=[RefundRow(booking_ref="ABC123", amount_cents=4_890, fee_cents=0)],
    )
    diffs = diff_states(expected, actual)
    assert len(diffs) == 1
    assert diffs[0].field == "refunds"


def test_all_differences_are_reported_not_just_the_first() -> None:
    """The failure taxonomy needs the full picture, so diffing does not
    short-circuit on the first mismatch."""
    expected = WorldState(booking_statuses={"A": "CANCELLED", "B": "ACTIVE"}, escalation_count=1)
    actual = WorldState(booking_statuses={"A": "ACTIVE", "B": "CANCELLED"}, escalation_count=0)
    diffs = diff_states(expected, actual)
    assert len(diffs) == 3
    assert {d.field for d in diffs} == {
        "booking[A].status",
        "booking[B].status",
        "escalation_count",
    }


def test_missing_refund_is_reported_against_an_expected_one() -> None:
    expected = WorldState(
        booking_statuses={"A": "CANCELLED"},
        refunds=[RefundRow(booking_ref="A", amount_cents=1_000, fee_cents=0)],
    )
    actual = WorldState(booking_statuses={"A": "CANCELLED"}, refunds=[])
    assert [d.field for d in diff_states(expected, actual)] == ["refunds"]


def test_snapshot_ignores_audit_log(make_world: WorldFactory) -> None:
    """Audit rows are diagnostic; including them would make exact comparison
    impossible since refused attempts vary run to run."""
    from flywheel.world.db import write_audit

    conn, (ref,) = make_world(BookingSpec())
    before = snapshot(conn)
    write_audit(
        conn,
        tool="issue_refund",
        booking_ref=ref,
        allowed=False,
        violation="P4_NON_REFUNDABLE_FARE",
        payload={"amount_cents": 999},
    )
    assert snapshot(conn) == before

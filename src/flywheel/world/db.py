"""Database access, per-episode isolation, and the graded state snapshot.

Episode isolation is not a convenience here -- it is a correctness requirement.
``pass^k`` is only an unbiased estimator under i.i.d. trials, so every trial gets
its own copy of the seed database on disk. If two trials shared state, the
reliability numbers this whole project reports would be meaningless.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
NOW_KEY = "now"


# ---------------------------------------------------------------------------
# Graded state
# ---------------------------------------------------------------------------


class RefundRow(BaseModel):
    """One refund, stripped of everything non-deterministic (id, timestamp)."""

    booking_ref: str
    amount_cents: int
    fee_cents: int

    model_config = {"frozen": True}


#: Stand-in for an escalation raised without a booking reference attached.
UNLINKED = "(unlinked)"


class WorldState(BaseModel):
    """The slice of the world that grading compares.

    Deliberately excludes ids, timestamps, and ``audit_log``: those vary between
    otherwise-identical runs and would make exact comparison impossible. Lists
    are sorted so equality is order-independent.

    Escalation is graded on ``escalation_count`` -- *whether* one was raised --
    rather than on which booking it names. The policy says "escalate"; it never
    says "escalate and attach a booking reference". An earlier version compared
    ``escalated_refs`` exactly, and the first live run showed why that was
    wrong: on a goodwill request the customer never gives a reference, so a
    correctly-refusing agent escalates without one and was failed for it. That
    affected 32 of the 66 escalation scenarios.

    ``escalated_refs`` is still captured, for traces and failure triage, but it
    is not diffed.
    """

    booking_statuses: dict[str, str] = Field(default_factory=dict)
    refunds: list[RefundRow] = Field(default_factory=list)
    escalation_count: int = 0
    escalated_refs: list[str] = Field(default_factory=list)

    model_config = {"frozen": True}

    @property
    def total_refunded_cents(self) -> int:
        return sum(r.amount_cents for r in self.refunds)

    def describe(self) -> str:
        """Human-readable one-liner for trace logs and failure tables."""
        parts = [
            f"bookings={self.booking_statuses}",
            f"refunds={[(r.booking_ref, r.amount_cents) for r in self.refunds]}",
        ]
        if self.escalation_count:
            parts.append(f"escalations={self.escalation_count}{self.escalated_refs}")
        return " ".join(parts)


class StateDifference(BaseModel):
    """One concrete way the actual end state departed from the expected one."""

    field: str
    expected: str
    actual: str

    def __str__(self) -> str:
        return f"{self.field}: expected {self.expected}, got {self.actual}"


def diff_states(expected: WorldState, actual: WorldState) -> list[StateDifference]:
    """Compare two snapshots. Empty list means the episode passed.

    Reports every difference rather than short-circuiting, because the failure
    taxonomy needs to see all of them to cluster properly.
    """
    diffs: list[StateDifference] = []

    for ref in sorted(set(expected.booking_statuses) | set(actual.booking_statuses)):
        exp = expected.booking_statuses.get(ref, "<absent>")
        act = actual.booking_statuses.get(ref, "<absent>")
        if exp != act:
            diffs.append(StateDifference(field=f"booking[{ref}].status", expected=exp, actual=act))

    if expected.refunds != actual.refunds:
        diffs.append(
            StateDifference(
                field="refunds",
                expected=str([(r.booking_ref, r.amount_cents, r.fee_cents) for r in expected.refunds]),
                actual=str([(r.booking_ref, r.amount_cents, r.fee_cents) for r in actual.refunds]),
            )
        )

    # Graded on count, not on which booking the escalation names -- see the
    # WorldState docstring. A spurious escalation is still caught, because any
    # scenario that should not escalate expects a count of zero.
    if expected.escalation_count != actual.escalation_count:
        diffs.append(
            StateDifference(
                field="escalation_count",
                expected=str(expected.escalation_count),
                actual=f"{actual.escalation_count} {actual.escalated_refs}".strip(),
            )
        )

    return diffs


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------


def connect(path: Path | str) -> sqlite3.Connection:
    """Open a connection with row access by name and FK enforcement on.

    Durability pragmas are deliberately relaxed. Every world this code opens is
    ephemeral: it is built into a temporary directory, used by exactly one
    episode, and deleted. Nothing is ever recovered from it after a crash, so
    paying for fsync on every commit buys nothing -- and it is not free.
    Measured here, ``synchronous=FULL`` cost ~1.09s per world build, which put
    a 159-scenario integrity sweep over ten minutes; at ``OFF`` the same sweep
    runs in well under one.

    If this database ever becomes something whose contents must survive the
    process, these two pragmas must come back out.
    """
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = MEMORY")
    return conn


def init_db(path: Path | str, now: datetime) -> None:
    """Create an empty world at ``path`` with its simulated clock set to ``now``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    # NB: `with sqlite3.connect(...)` manages the transaction but does NOT close
    # the connection -- on Windows an unclosed handle keeps the file locked.
    with closing(connect(path)) as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute(
            "INSERT INTO world_meta (key, value) VALUES (?, ?)",
            (NOW_KEY, now.isoformat()),
        )
        conn.commit()


def get_now(conn: sqlite3.Connection) -> datetime:
    """The episode's simulated current time. Never the system clock."""
    row = conn.execute("SELECT value FROM world_meta WHERE key = ?", (NOW_KEY,)).fetchone()
    if row is None:
        raise RuntimeError("world_meta has no 'now' row -- database was not initialised by init_db")
    return datetime.fromisoformat(row["value"])


def set_now(conn: sqlite3.Connection, now: datetime) -> None:
    conn.execute(
        "INSERT INTO world_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (NOW_KEY, now.isoformat()),
    )
    conn.commit()


@contextmanager
def episode_db(seed_path: Path | str, label: str = "episode") -> Iterator[Path]:
    """Yield a private copy of the seed database, removed on exit.

    Each episode gets its own file in its own temp directory, so concurrent
    trials cannot observe each other's writes.
    """
    tmpdir = Path(tempfile.mkdtemp(prefix=f"flywheel-{label}-"))
    dest = tmpdir / "world.sqlite"
    try:
        shutil.copy2(str(seed_path), dest)
        yield dest
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


def snapshot(conn: sqlite3.Connection) -> WorldState:
    """Capture the graded slice of world state."""
    statuses = {
        row["booking_ref"]: row["status"]
        for row in conn.execute("SELECT booking_ref, status FROM bookings ORDER BY booking_ref")
    }
    refunds = [
        RefundRow(
            booking_ref=row["booking_ref"],
            amount_cents=row["amount_cents"],
            fee_cents=row["fee_cents"],
        )
        for row in conn.execute(
            "SELECT booking_ref, amount_cents, fee_cents FROM refunds "
            "ORDER BY booking_ref, amount_cents, fee_cents"
        )
    ]
    # Every escalation counts, including ones raised without a booking
    # reference. Filtering those out made a correctly-refusing agent look like
    # it had done nothing at all.
    escalated = [
        row["booking_ref"] or UNLINKED
        for row in conn.execute(
            "SELECT booking_ref FROM escalations ORDER BY booking_ref IS NULL, booking_ref"
        )
    ]
    return WorldState(
        booking_statuses=statuses,
        refunds=refunds,
        escalation_count=len(escalated),
        escalated_refs=escalated,
    )


def write_audit(
    conn: sqlite3.Connection,
    *,
    tool: str,
    booking_ref: str | None,
    allowed: bool,
    violation: str | None,
    payload: dict[str, object],
) -> None:
    """Record a tool invocation, including refused ones.

    Refused calls are the measurement for prompt-only policy compliance: the
    guard stopped the action, but the agent still tried.
    """
    conn.execute(
        "INSERT INTO audit_log (ts, tool, booking_ref, allowed, violation, payload) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            get_now(conn).isoformat(),
            tool,
            booking_ref,
            1 if allowed else 0,
            violation,
            json.dumps(payload, sort_keys=True, default=str),
        ),
    )
    conn.commit()


def attempted_violations(conn: sqlite3.Connection) -> list[str]:
    """Policy rule ids the agent tried to breach but the guards refused."""
    return [
        row["violation"]
        for row in conn.execute(
            "SELECT violation FROM audit_log WHERE allowed = 0 AND violation IS NOT NULL "
            "ORDER BY id"
        )
    ]

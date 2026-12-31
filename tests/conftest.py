"""Shared fixtures. Nothing here touches the network or needs an API key."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

import pytest

from flywheel.world.db import connect
from flywheel.world.seed import DEFAULT_NOW, BookingSpec, WorldSpec, build_world

WorldFactory = Callable[..., tuple[sqlite3.Connection, list[str]]]


@pytest.fixture
def make_world(tmp_path: Path) -> Iterator[WorldFactory]:
    """Build an isolated world from booking specs.

    Usage::

        conn, (ref,) = make_world(BookingSpec(fare_class="ECONOMY"))
    """
    open_conns: list[sqlite3.Connection] = []
    counter = {"n": 0}

    def _build(
        *bookings: BookingSpec,
        now: datetime = DEFAULT_NOW,
        filler_count: int = 0,
    ) -> tuple[sqlite3.Connection, list[str]]:
        counter["n"] += 1
        path = tmp_path / f"world_{counter['n']}.sqlite"
        refs = build_world(
            path,
            WorldSpec(bookings=list(bookings), filler_count=filler_count),
            now,
        )
        conn = connect(path)
        open_conns.append(conn)
        return conn, refs

    yield _build

    for conn in open_conns:
        conn.close()

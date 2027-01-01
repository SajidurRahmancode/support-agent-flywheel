"""Observability: episode context, log plumbing, and cost attribution.

Logging that is never tested is how you find out during a 900-episode sweep
that nothing was recorded. These cover the parts that would fail silently.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import pytest

from flywheel.llm import Completion, CostTracker
from flywheel.obs import (
    ROLE_AGENT,
    ROLE_CUSTOMER,
    ROLE_JUDGE,
    CostEntry,
    CostLedger,
    current_episode,
    episode_context,
    episode_label,
    role_context,
    setup_logging,
)

# --- Episode context -------------------------------------------------------


def test_episode_context_sets_and_restores() -> None:
    assert current_episode() is None
    with episode_context("s06_economy", 2):
        assert current_episode() == ("s06_economy", 2)
        assert episode_label() == "s06_economy#2"
    assert current_episode() is None
    assert episode_label() == "-"


def test_episode_contexts_nest() -> None:
    with episode_context("outer", 0):
        with episode_context("inner", 1):
            assert episode_label() == "inner#1"
        assert episode_label() == "outer#0"


async def test_concurrent_episodes_keep_separate_labels() -> None:
    """The reason this uses contextvars rather than a global.

    Episodes run concurrently under asyncio; a module-level variable would let
    one task's identifier leak into another's log lines and cost entries.
    """
    seen: dict[str, str] = {}

    async def episode(name: str, trial: int, delay: float) -> None:
        with episode_context(name, trial):
            await asyncio.sleep(delay)  # force interleaving
            seen[name] = episode_label()

    await asyncio.gather(
        episode("alpha", 0, 0.03),
        episode("beta", 1, 0.01),
        episode("gamma", 2, 0.02),
    )
    assert seen == {"alpha": "alpha#0", "beta": "beta#1", "gamma": "gamma#2"}


def test_role_context_defaults_and_restores() -> None:
    with role_context(ROLE_AGENT):
        assert current_episode() is None  # roles and episodes are independent
    with episode_context("s", 0), role_context(ROLE_JUDGE):
        assert episode_label() == "s#0"


# --- Log plumbing ----------------------------------------------------------


def test_jsonl_sidecar_captures_episode_role_and_extras(tmp_path: Path) -> None:
    path = tmp_path / "run.log.jsonl"
    setup_logging("CRITICAL", jsonl_path=path)  # console silent, file verbose
    try:
        log = logging.getLogger("flywheel.test")
        with episode_context("s09_business", 1), role_context(ROLE_AGENT):
            log.debug("a thing happened", extra={"extra_fields": {"cost_usd": 0.5}})
    finally:
        logging.getLogger().handlers.clear()

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 1
    assert rows[0]["episode"] == "s09_business#1"
    assert rows[0]["role"] == ROLE_AGENT
    assert rows[0]["cost_usd"] == 0.5
    assert rows[0]["level"] == "DEBUG"


def test_sidecar_stays_verbose_when_console_is_quiet(tmp_path: Path) -> None:
    """A quiet terminal must not mean a quiet log file -- that is the file's
    entire purpose after a sweep fails."""
    path = tmp_path / "run.log.jsonl"
    setup_logging("ERROR", jsonl_path=path)
    try:
        logging.getLogger("flywheel.test").debug("debug detail")
    finally:
        logging.getLogger().handlers.clear()
    assert "debug detail" in path.read_text(encoding="utf-8")


def test_noisy_http_libraries_are_quietened(tmp_path: Path) -> None:
    setup_logging("INFO", jsonl_path=tmp_path / "x.jsonl")
    try:
        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("openai").level == logging.WARNING
    finally:
        logging.getLogger().handlers.clear()


def test_setup_is_idempotent(tmp_path: Path) -> None:
    """Called twice must not duplicate every line."""
    path = tmp_path / "x.jsonl"
    setup_logging("INFO", jsonl_path=path)
    setup_logging("INFO", jsonl_path=path)
    try:
        logging.getLogger("flywheel.test").info("once")
    finally:
        logging.getLogger().handlers.clear()
    assert path.read_text(encoding="utf-8").count('"msg": "once"') == 1


# --- Cost ledger -----------------------------------------------------------


def _entry(**kw: object) -> CostEntry:
    base: dict[str, object] = {
        "model": "deepseek/deepseek-v4.1-flash-1214",
        "role": ROLE_AGENT,
        "scenario_id": "s01",
        "trial": 0,
        "prompt_tokens": 1000,
        "completion_tokens": 100,
        "cost_usd": 0.001,
        "cached": False,
        "latency_s": 1.0,
    }
    base.update(kw)
    return CostEntry(**base)  # type: ignore[arg-type]


def test_ledger_totals_exclude_cached_calls() -> None:
    led = CostLedger()
    led.record(_entry(cost_usd=0.01))
    led.record(_entry(cost_usd=0.01, cached=True))
    assert led.call_count == 2
    assert led.cached_count == 1
    assert led.total_usd == pytest.approx(0.01)


def test_ledger_attributes_cost_by_role() -> None:
    """The question the ledger exists to answer: what did each component cost?"""
    led = CostLedger()
    led.record(_entry(role=ROLE_AGENT, cost_usd=0.010))
    led.record(_entry(role=ROLE_AGENT, cost_usd=0.020))
    led.record(_entry(role=ROLE_CUSTOMER, cost_usd=0.005))
    led.record(_entry(role=ROLE_JUDGE, cost_usd=0.001))

    by_role = led.group("role")
    assert by_role[ROLE_AGENT]["cost_usd"] == pytest.approx(0.030)
    assert by_role[ROLE_AGENT]["calls"] == 2
    assert by_role[ROLE_CUSTOMER]["cost_usd"] == pytest.approx(0.005)
    assert by_role[ROLE_JUDGE]["cost_usd"] == pytest.approx(0.001)


def test_ledger_attributes_cost_by_model_and_scenario() -> None:
    led = CostLedger()
    led.record(_entry(model="a/one", scenario_id="cheap", cost_usd=0.001))
    led.record(_entry(model="b/two", scenario_id="pricey", cost_usd=0.050))
    led.record(_entry(model="b/two", scenario_id="pricey", cost_usd=0.020))

    assert led.group("model")["b/two"]["cost_usd"] == pytest.approx(0.070)
    top = led.most_expensive_scenarios(limit=2)
    assert top[0][0] == "pricey"
    assert top[0][1] == pytest.approx(0.070)
    assert top[0][2] == 2


def test_ledger_report_names_the_expensive_component() -> None:
    led = CostLedger()
    led.record(_entry(role=ROLE_AGENT, cost_usd=0.09))
    led.record(_entry(role=ROLE_CUSTOMER, cost_usd=0.01))
    text = led.report()
    assert "By component" in text
    assert ROLE_AGENT in text
    assert "90.0%" in text  # the agent's share of spend


def test_empty_ledger_reports_cleanly() -> None:
    assert "No model calls" in CostLedger().report()


# --- Tracker integration ---------------------------------------------------


async def test_tracker_attributes_each_call_to_its_episode_and_role() -> None:
    """End to end: a call made inside an episode lands in the ledger tagged."""
    tracker = CostTracker(ceiling_usd=10.0)
    with episode_context("s17_above_limit", 3), role_context(ROLE_CUSTOMER):
        await tracker.record(
            Completion(
                content="hi", model="deepseek/x",
                prompt_tokens=10, completion_tokens=5, cost_usd=0.002,
            ),
            latency_s=0.4,
        )

    (entry,) = tracker.ledger.entries
    assert entry.scenario_id == "s17_above_limit"
    assert entry.trial == 3
    assert entry.role == ROLE_CUSTOMER
    assert entry.model == "deepseek/x"
    assert entry.latency_s == pytest.approx(0.4)
    assert tracker.ledger.total_usd == pytest.approx(0.002)


async def test_calls_outside_an_episode_are_still_recorded() -> None:
    """A judge pass runs outside any episode; it must not be dropped."""
    tracker = CostTracker(ceiling_usd=10.0)
    await tracker.record(Completion(content="x", model="m", cost_usd=0.003))
    (entry,) = tracker.ledger.entries
    assert entry.scenario_id == "-"
    assert entry.trial == -1
    assert tracker.ledger.total_usd == pytest.approx(0.003)

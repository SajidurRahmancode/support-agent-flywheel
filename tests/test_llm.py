"""Transport-layer policy: sampling params, spend ceiling, response cache.

No API key and no network. These cover the parts that decide what gets *sent*
and what gets *spent*, which is where a silent mistake is most expensive.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from flywheel.llm import (
    Completion,
    CostCeilingError,
    CostTracker,
    ResponseCache,
    ToolCall,
    cache_key,
    estimate_cost_usd,
    rejects_sampling_params,
)

# --- Sampling parameter policy ---------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-sonnet-5",
        "anthropic/claude-sonnet-5:batch",
        "anthropic/claude-opus-5",
        "anthropic/claude-sonnet-4-6",
    ],
)
def test_claude_46plus_family_rejects_sampling_params(model: str) -> None:
    """Sending temperature to these returns HTTP 400, so the client must drop it."""
    assert rejects_sampling_params(model) is True


@pytest.mark.parametrize(
    "model",
    [
        "deepseek/deepseek-chat-v3.1",
        "deepseek/deepseek-chat",
        "qwen/qwen-2.5-72b-instruct",
    ],
)
def test_other_models_accept_sampling_params(model: str) -> None:
    """The user simulator depends on this: temperature 1.0 is what produces the
    conversational variation that makes repeat trials differ at all."""
    assert rejects_sampling_params(model) is False


# --- Cost estimation -------------------------------------------------------


def test_cost_estimate_matches_published_rates() -> None:
    """Sonnet 5 is $2/$10 per 1M tokens."""
    assert estimate_cost_usd("anthropic/claude-sonnet-5", 1_000_000, 1_000_000) == pytest.approx(
        12.00
    )
    assert estimate_cost_usd("anthropic/claude-sonnet-5", 10_000, 2_000) == pytest.approx(0.04)


def test_batch_variant_is_half_price() -> None:
    full = estimate_cost_usd("anthropic/claude-sonnet-5", 100_000, 10_000)
    batch = estimate_cost_usd("anthropic/claude-sonnet-5:batch", 100_000, 10_000)
    assert batch == pytest.approx(full / 2)


def test_unknown_model_estimates_zero_rather_than_crashing() -> None:
    assert estimate_cost_usd("who/knows", 1_000, 1_000) == 0.0


# --- Cost ceiling ----------------------------------------------------------


async def test_tracker_accumulates_spend() -> None:
    tracker = CostTracker(ceiling_usd=10.0)
    await tracker.record(
        Completion(content="x", prompt_tokens=100, completion_tokens=50, cost_usd=0.25)
    )
    await tracker.record(
        Completion(content="y", prompt_tokens=100, completion_tokens=50, cost_usd=0.25)
    )
    assert tracker.spent_usd == pytest.approx(0.50)
    assert tracker.calls == 2
    assert tracker.prompt_tokens == 200


async def test_ceiling_is_a_hard_abort_not_a_warning() -> None:
    tracker = CostTracker(ceiling_usd=1.0)
    await tracker.record(Completion(content="a", cost_usd=0.6))
    with pytest.raises(CostCeilingError, match="reached the ceiling"):
        await tracker.record(Completion(content="b", cost_usd=0.6))


async def test_cached_responses_do_not_count_against_spend() -> None:
    tracker = CostTracker(ceiling_usd=1.0)
    for _ in range(50):
        await tracker.record(Completion(content="a", cost_usd=0.9, cached=True))
    assert tracker.spent_usd == 0.0
    assert tracker.cache_hits == 50


# --- Response cache --------------------------------------------------------


def test_cache_round_trips_and_flags_the_hit(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c")
    original = Completion(
        content="hello",
        tool_calls=[ToolCall(id="1", name="get_booking", arguments='{"booking_ref":"ABC123"}')],
        prompt_tokens=10,
        completion_tokens=5,
        cost_usd=0.001,
    )
    cache.put("k1", original)
    hit = cache.get("k1")

    assert hit is not None
    assert hit.content == "hello"
    assert hit.tool_calls == original.tool_calls
    assert hit.cached is True  # so the tracker can exclude it from spend
    assert original.cached is False  # the stored copy is unchanged


def test_cache_miss_returns_none(tmp_path: Path) -> None:
    assert ResponseCache(tmp_path / "c").get("absent") is None


def test_disabled_cache_never_reads_or_writes(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c", enabled=False)
    cache.put("k", Completion(content="x"))
    assert cache.get("k") is None


def test_corrupt_cache_entry_is_treated_as_a_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c")
    (cache.dir / "bad.json").write_text("{ truncated", encoding="utf-8")
    assert cache.get("bad") is None


# --- Cache keys ------------------------------------------------------------


def test_identical_requests_share_a_key() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    assert cache_key("m", msgs, max_tokens=100) == cache_key("m", msgs, max_tokens=100)


def test_key_changes_with_every_input_that_affects_the_response() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    base = cache_key("m", msgs, max_tokens=100)
    assert cache_key("other", msgs, max_tokens=100) != base
    assert cache_key("m", [{"role": "user", "content": "bye"}], max_tokens=100) != base
    assert cache_key("m", msgs, max_tokens=200) != base
    assert cache_key("m", msgs, max_tokens=100, temperature=1.0) != base


def test_key_is_order_independent_for_params() -> None:
    msgs = [{"role": "user", "content": "hi"}]
    assert cache_key("m", msgs, a=1, b=2) == cache_key("m", msgs, b=2, a=1)

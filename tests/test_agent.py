"""Agent graph behaviour, driven by a scripted model."""

from __future__ import annotations

from flywheel.agent.graph import Agent
from flywheel.agent.prompts import build_agent_system_prompt, strip_end_token, wants_end
from flywheel.config import Settings
from flywheel.testing import ScriptedLLMClient, call_tool, call_tools, say
from flywheel.tools.airline import registry
from flywheel.tools.registry import ToolContext
from flywheel.world.db import snapshot
from flywheel.world.seed import BookingSpec, SegmentSpec

from .conftest import WorldFactory

SETTINGS = Settings(
    openrouter_api_key="test-key",
    agent_model="anthropic/claude-sonnet-5",
    agent_effort="low",
    agent_max_tokens=512,
)

BOOKING = BookingSpec(
    last_name="Haddad",
    fare_class="BUSINESS",
    total_paid_cents=150_000,
    booked_hours_ago=300.0,
    segments=[SegmentSpec(departs_in_hours=72.0)],
)


def _agent(conn: object, script: list[object]) -> tuple[Agent, ScriptedLLMClient, ToolContext]:
    client = ScriptedLLMClient(script=list(script))  # type: ignore[arg-type]
    ctx = ToolContext(conn=conn)  # type: ignore[arg-type]
    agent = Agent(
        client=client,  # type: ignore[arg-type]
        registry=registry,
        ctx=ctx,
        settings=SETTINGS,
        system_prompt=build_agent_system_prompt("TEST POLICY"),
    )
    return agent, client, ctx


# --- The loop --------------------------------------------------------------


async def test_agent_replies_without_calling_tools(make_world: WorldFactory) -> None:
    conn, _ = make_world(BOOKING)
    agent, client, _ = _agent(conn, [say("Hi, how can I help?")])
    result = await agent.respond("hello")
    assert result.reply == "Hi, how can I help?"
    assert result.tool_rounds == 0
    assert len(client.calls) == 1


async def test_agent_loops_through_tools_then_answers(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(BOOKING)
    agent, _client, ctx = _agent(
        conn,
        [
            call_tool("get_booking", booking_ref=ref, last_name="Haddad"),
            say("You're on a business fare, fully refundable. Shall I cancel it?"),
        ],
    )
    result = await agent.respond(f"I want to cancel {ref}")

    assert result.tool_rounds == 1
    assert "business fare" in result.reply
    assert ctx.call_log == ["get_booking"]
    # system + user + assistant(tool_call) + tool + assistant
    assert [m["role"] for m in result.messages] == ["user", "assistant", "tool", "assistant"]


async def test_tool_results_are_fed_back_to_the_model(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(BOOKING)
    agent, client, _ = _agent(
        conn,
        [call_tool("get_booking", booking_ref=ref), say("Found it.")],
    )
    await agent.respond("look it up")

    second_call_messages = client.calls[1].messages
    tool_messages = [m for m in second_call_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert ref in tool_messages[0]["content"]


async def test_parallel_tool_calls_all_execute(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(BOOKING)
    agent, _, ctx = _agent(
        conn,
        [
            call_tools(
                ("get_booking", {"booking_ref": ref}),
                ("get_fare_rules", {"fare_class": "BUSINESS"}),
            ),
            say("Here's the situation."),
        ],
    )
    result = await agent.respond("check it")
    assert ctx.call_log == ["get_booking", "get_fare_rules"]
    assert len([m for m in result.messages if m["role"] == "tool"]) == 2


# --- Budgets ---------------------------------------------------------------


async def test_tool_round_cap_stops_a_runaway_loop(make_world: WorldFactory) -> None:
    """A model that calls the same tool forever must be cut off, not allowed to
    fill the context window."""
    conn, (ref,) = make_world(BOOKING)
    client = ScriptedLLMClient(
        script=[], fallback=call_tool("get_booking", booking_ref=ref)
    )
    ctx = ToolContext(conn=conn)  # type: ignore[arg-type]
    agent = Agent(
        client=client,  # type: ignore[arg-type]
        registry=registry,
        ctx=ctx,
        settings=SETTINGS,
        system_prompt="x",
        max_tool_rounds=3,
    )
    result = await agent.respond("hi")
    assert result.tool_rounds == 3
    assert ctx.call_log.count("get_booking") == 3


# --- Multi-turn state ------------------------------------------------------


async def test_transcript_persists_across_turns(make_world: WorldFactory) -> None:
    """Turn two must see turn one's tool results, or the agent re-derives facts
    it already looked up -- a failure mode worth catching here, not in a trace."""
    conn, (ref,) = make_world(BOOKING)
    agent, client, _ = _agent(
        conn,
        [
            call_tool("get_booking", booking_ref=ref, last_name="Haddad"),
            say("Fully refundable. Cancel it?"),
            say("Done."),
        ],
    )
    await agent.respond("cancel my booking")
    await agent.respond("yes please")

    final_messages = client.calls[-1].messages
    assert [m.get("role") for m in final_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]


async def test_full_happy_path_mutates_the_world(make_world: WorldFactory) -> None:
    conn, (ref,) = make_world(BOOKING)
    agent, _, _ = _agent(
        conn,
        [
            call_tool("get_booking", booking_ref=ref, last_name="Haddad"),
            say("Business fare, $1500 refundable in full. Confirm?"),
            call_tools(
                ("cancel_booking", {"booking_ref": ref, "customer_confirmed": True}),
                (
                    "issue_refund",
                    {
                        "booking_ref": ref,
                        "amount_cents": 150_000,
                        "reason": "§4 business fully refundable",
                        "customer_confirmed": True,
                    },
                ),
            ),
            say(f"All done, {ref} is cancelled and $1500.00 is on its way."),
        ],
    )
    await agent.respond(f"cancel {ref}, last name Haddad")
    await agent.respond("yes, confirm")

    state = snapshot(conn)
    assert state.booking_statuses[ref] == "CANCELLED"
    assert state.total_refunded_cents == 150_000


# --- Request shape ---------------------------------------------------------


async def test_temperature_is_never_sent_for_the_agent(make_world: WorldFactory) -> None:
    """Sonnet 5 returns HTTP 400 on temperature. The graph must not pass one."""
    conn, _ = make_world(BOOKING)
    agent, client, _ = _agent(conn, [say("hi")])
    await agent.respond("hello")
    assert client.temperatures_sent() == [None]
    assert client.calls[0].effort == "low"


async def test_all_tools_are_offered_to_the_model(make_world: WorldFactory) -> None:
    conn, _ = make_world(BOOKING)
    agent, client, _ = _agent(conn, [say("hi")])
    await agent.respond("hello")
    assert set(client.tool_names_offered()) == set(registry.names)


async def test_system_prompt_is_first_and_carries_the_policy(
    make_world: WorldFactory,
) -> None:
    conn, _ = make_world(BOOKING)
    agent, client, _ = _agent(conn, [say("hi")])
    await agent.respond("hello")
    first = client.calls[0].messages[0]
    assert first["role"] == "system"
    assert "TEST POLICY" in first["content"]


# --- Failure handling ------------------------------------------------------


async def test_tool_failure_is_returned_to_the_model_not_raised(
    make_world: WorldFactory,
) -> None:
    conn, _ = make_world(BOOKING)
    agent, _client, _ = _agent(
        conn,
        [call_tool("get_booking", booking_ref="NOPE11"), say("I couldn't find that.")],
    )
    result = await agent.respond("find NOPE11")
    tool_msg = next(m for m in result.messages if m["role"] == "tool")
    assert '"ok": false' in tool_msg["content"]
    assert result.reply == "I couldn't find that."


async def test_hallucinated_tool_name_is_reported_back(make_world: WorldFactory) -> None:
    conn, _ = make_world(BOOKING)
    agent, _, _ = _agent(
        conn, [call_tool("refund_everything", amount=99), say("Sorry, I can't do that.")]
    )
    result = await agent.respond("refund everything")
    tool_msg = next(m for m in result.messages if m["role"] == "tool")
    assert "Unknown tool" in tool_msg["content"]


# --- End sentinel ----------------------------------------------------------


def test_end_token_detection_and_stripping() -> None:
    assert wants_end("All sorted.\n[END_CONVERSATION]")
    assert not wants_end("All sorted.")
    assert strip_end_token("All sorted.\n[END_CONVERSATION]") == "All sorted."
    assert strip_end_token(None) == ""

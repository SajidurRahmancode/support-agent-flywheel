"""The outer loop: agent talks to the simulated customer until someone stops.

Separate from the agent graph on purpose. The graph budgets *tool rounds* within
one turn; this budgets *conversation turns*. Conflating them lets a single greedy
turn that burns twenty tool calls masquerade as twenty turns of dialogue, which
makes the turn-count metric meaningless.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from flywheel.agent.graph import Agent
from flywheel.agent.prompts import strip_end_token, wants_end
from flywheel.llm import CostCeilingError
from flywheel.sim.user import SimulatedCustomer


class EndReason(StrEnum):
    """Why the conversation stopped. Distinguishes clean ends from timeouts."""

    CUSTOMER_SATISFIED = "customer_satisfied"
    AGENT_CLOSED = "agent_closed"
    TURN_LIMIT = "turn_limit"
    ERROR = "error"


class Turn(BaseModel):
    """One exchange, for the trace and the tone judge."""

    index: int
    customer: str
    agent: str
    tool_calls: list[str] = Field(default_factory=list)


class Transcript(BaseModel):
    """The full conversation plus how it ended."""

    turns: list[Turn] = Field(default_factory=list)
    end_reason: EndReason = EndReason.TURN_LIMIT
    error: str | None = None

    @property
    def turn_count(self) -> int:
        return len(self.turns)

    @property
    def all_tool_calls(self) -> list[str]:
        return [t for turn in self.turns for t in turn.tool_calls]

    def as_text(self) -> str:
        """Readable rendering, used by the judge and by failure triage."""
        lines: list[str] = []
        for turn in self.turns:
            lines.append(f"CUSTOMER: {turn.customer}")
            if turn.tool_calls:
                lines.append(f"  [tools: {', '.join(turn.tool_calls)}]")
            lines.append(f"AGENT: {turn.agent}")
        lines.append(f"[ended: {self.end_reason.value}]")
        return "\n".join(lines)


async def run_conversation(
    *,
    agent: Agent,
    customer: SimulatedCustomer,
    opening_message: str,
    max_turns: int,
) -> Transcript:
    """Drive agent and customer alternately until an end condition.

    The opening message is fixed by the scenario rather than generated, so every
    trial of a scenario starts from an identical first customer turn. Letting the
    simulator invent the opener would add variance at the very point where the
    scenarios are supposed to be comparable.
    """
    transcript = Transcript()
    customer_message = opening_message

    for index in range(max_turns):
        try:
            result = await agent.respond(customer_message)
        except CostCeilingError:
            # Must propagate: the ceiling aborts the whole sweep. Recording it as
            # a per-episode error would turn the kill switch into a log line and
            # let the run keep spending.
            raise
        except Exception as exc:
            transcript.end_reason = EndReason.ERROR
            transcript.error = f"{type(exc).__name__}: {exc}"
            return transcript

        agent_reply = strip_end_token(result.reply)
        tools_this_turn = [
            call["function"]["name"]
            for message in result.messages
            if message.get("role") == "assistant"
            for call in message.get("tool_calls", [])
        ]
        # `result.messages` is the whole transcript, so subtract what we already
        # recorded to get just this turn's calls.
        already = len(transcript.all_tool_calls)
        transcript.turns.append(
            Turn(
                index=index,
                customer=customer_message,
                agent=agent_reply,
                tool_calls=tools_this_turn[already:],
            )
        )

        if wants_end(result.reply):
            transcript.end_reason = EndReason.AGENT_CLOSED
            return transcript

        try:
            customer_message = await customer.respond(agent_reply)
        except CostCeilingError:
            raise
        except Exception as exc:
            transcript.end_reason = EndReason.ERROR
            transcript.error = f"user simulator: {type(exc).__name__}: {exc}"
            return transcript

        if customer.finished:
            transcript.end_reason = EndReason.CUSTOMER_SATISFIED
            return transcript

    transcript.end_reason = EndReason.TURN_LIMIT
    return transcript

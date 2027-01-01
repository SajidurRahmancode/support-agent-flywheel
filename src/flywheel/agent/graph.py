"""The agent: a LangGraph model node and tool node.

Scope note -- this graph is the *inner* loop only: model -> tools -> model, until
the model stops calling tools and produces a message for the customer. The outer
loop (agent <-> simulated customer) lives in ``sim/conversation.py``, because
conversation turns and tool rounds need separate budgets. A single greedy turn
burning 20 tool calls should not count as 20 conversation turns.

``ToolContext`` is held in a closure rather than in graph state: it wraps a live
SQLite connection, which is not serialisable into a checkpoint.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from flywheel.config import Settings
from flywheel.llm import Completion, LLMClient
from flywheel.obs import ROLE_AGENT, log_extra, role_context
from flywheel.tools.registry import ToolContext, ToolRegistry

log = logging.getLogger(__name__)


class AgentState(TypedDict):
    """Graph state. Messages are OpenAI wire format, so they serialise cleanly."""

    messages: Annotated[list[dict[str, Any]], operator.add]
    tool_rounds: Annotated[int, operator.add]


@dataclass
class AgentTurnResult:
    """What one agent turn produced."""

    reply: str
    messages: list[dict[str, Any]]
    tool_rounds: int
    completions: list[Completion]

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.completions)


def build_agent_graph(
    *,
    client: LLMClient,
    registry: ToolRegistry,
    ctx: ToolContext,
    settings: Settings,
    system_prompt: str,
    max_tool_rounds: int = 10,
    completions_sink: list[Completion] | None = None,
) -> Any:
    """Compile a graph bound to one episode's tools and database.

    ``max_tool_rounds`` bounds a single turn. Without it a confused agent can
    loop on a failing tool until the context window fills, which shows up in the
    traces as an expensive non-answer rather than a clean failure.
    """
    sink = completions_sink if completions_sink is not None else []
    tool_schemas = registry.schemas()

    async def model_node(state: AgentState) -> dict[str, Any]:
        with role_context(ROLE_AGENT):
            completion = await client.complete(
                model=settings.agent_model,
                messages=[{"role": "system", "content": system_prompt}, *state["messages"]],
                tools=tool_schemas,
                # No temperature: the Claude 4.6+ family rejects it (HTTP 400).
                # Depth is controlled by effort instead.
                effort=settings.agent_effort,
                max_tokens=settings.agent_max_tokens,
            )
        sink.append(completion)

        message: dict[str, Any] = {"role": "assistant", "content": completion.content or ""}
        if completion.tool_calls:
            message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in completion.tool_calls
            ]
        return {"messages": [message], "tool_rounds": 0}

    async def tool_node(state: AgentState) -> dict[str, Any]:
        last = state["messages"][-1]
        results: list[dict[str, Any]] = []
        for call in last.get("tool_calls", []):
            fn = call["function"]
            outcome = registry.dispatch(ctx, fn["name"], fn.get("arguments", "{}"))
            if not outcome.ok:
                log.info(
                    "tool %s refused: %s", fn["name"], outcome.violation or outcome.error,
                    extra=log_extra(
                        event="tool_refused", tool=fn["name"],
                        violation=outcome.violation, error=outcome.error,
                    ),
                )
            results.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": outcome.to_json(),
                }
            )
        return {"messages": results, "tool_rounds": 1}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if not last.get("tool_calls"):
            return END
        if state["tool_rounds"] >= max_tool_rounds:
            # Budget spent. Stop rather than loop; the trace records the cap.
            log.warning(
                "tool-round cap of %d reached; ending the turn", max_tool_rounds,
                extra=log_extra(event="tool_round_cap", cap=max_tool_rounds),
            )
            return END
        return "tools"

    graph = StateGraph(AgentState)
    graph.add_node("model", model_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


class Agent:
    """One episode's agent: a compiled graph plus the running transcript."""

    def __init__(
        self,
        *,
        client: LLMClient,
        registry: ToolRegistry,
        ctx: ToolContext,
        settings: Settings,
        system_prompt: str,
        max_tool_rounds: int = 10,
    ) -> None:
        self.settings = settings
        self.completions: list[Completion] = []
        self.messages: list[dict[str, Any]] = []
        self._graph = build_agent_graph(
            client=client,
            registry=registry,
            ctx=ctx,
            settings=settings,
            system_prompt=system_prompt,
            max_tool_rounds=max_tool_rounds,
            completions_sink=self.completions,
        )

    async def respond(self, customer_message: str) -> AgentTurnResult:
        """Run one agent turn in reply to the customer."""
        before = len(self.completions)
        self.messages.append({"role": "user", "content": customer_message})

        final: AgentState = await self._graph.ainvoke(
            {"messages": list(self.messages), "tool_rounds": 0}
        )

        # The graph receives a copy of the transcript and returns the whole
        # thing; adopt it so tool calls and results persist into the next turn.
        self.messages = list(final["messages"])

        reply = ""
        for msg in reversed(self.messages):
            if msg["role"] == "assistant" and msg.get("content"):
                reply = str(msg["content"])
                break

        return AgentTurnResult(
            reply=reply,
            messages=list(self.messages),
            tool_rounds=int(final["tool_rounds"]),
            completions=self.completions[before:],
        )

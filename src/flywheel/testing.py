"""Test doubles for the LLM transport.

Ships inside the package rather than under ``tests/`` for two reasons: the CI
regression gate imports it to exercise the full runner without spending money,
and a reader evaluating the project can run the entire pipeline end to end with
no API key at all.

A scripted client is not a substitute for live measurement -- it cannot tell you
whether the *agent* is good. It tells you whether the *harness* is correct,
which is a different and prerequisite question.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from flywheel.config import Effort
from flywheel.llm import Completion, CostTracker, ToolCall


def say(text: str, *, cost_usd: float = 0.0001) -> Completion:
    """A plain assistant message with no tool calls."""
    return Completion(
        content=text,
        finish_reason="stop",
        prompt_tokens=100,
        completion_tokens=20,
        cost_usd=cost_usd,
        model="scripted",
    )


def call_tool(name: str, cost_usd: float = 0.0001, **arguments: Any) -> Completion:
    """An assistant turn that invokes exactly one tool."""
    return Completion(
        content=None,
        tool_calls=[
            ToolCall(id=f"call_{name}", name=name, arguments=json.dumps(arguments, sort_keys=True))
        ],
        finish_reason="tool_calls",
        prompt_tokens=100,
        completion_tokens=20,
        cost_usd=cost_usd,
        model="scripted",
    )



def call_tools(*calls: tuple[str, dict[str, Any]], cost_usd: float = 0.0001) -> Completion:
    """An assistant turn that invokes several tools in parallel."""
    return Completion(
        content=None,
        tool_calls=[
            ToolCall(id=f"call_{i}_{n}", name=n, arguments=json.dumps(a, sort_keys=True))
            for i, (n, a) in enumerate(calls)
        ],
        finish_reason="tool_calls",
        prompt_tokens=100,
        completion_tokens=20,
        cost_usd=cost_usd,
        model="scripted",
    )


@dataclass
class RecordedCall:
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    temperature: float | None
    effort: Effort | None


@dataclass
class ScriptedLLMClient:
    """Returns pre-programmed completions in order.

    Structurally compatible with :class:`flywheel.llm.LLMClient` for the one
    method the agent and simulator actually use.
    """

    script: list[Completion] = field(default_factory=list)
    #: Optional dynamic responder, consulted before the script. Receives the
    #: model id and the messages, so a fake can branch on conversation state.
    responder: Callable[[str, list[dict[str, Any]]], Completion | None] | None = None
    #: Returned once the script is exhausted, instead of raising. Useful for
    #: "and then the agent rambles forever" scenarios.
    fallback: Completion | None = None
    calls: list[RecordedCall] = field(default_factory=list)
    tracker: CostTracker = field(default_factory=lambda: CostTracker(ceiling_usd=1_000_000.0))

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        effort: Effort | None = None,
        max_tokens: int = 1024,
    ) -> Completion:
        self.calls.append(
            RecordedCall(
                model=model,
                messages=list(messages),
                tools=tools,
                temperature=temperature,
                effort=effort,
            )
        )

        if self.responder is not None:
            dynamic = self.responder(model, messages)
            if dynamic is not None:
                await self.tracker.record(dynamic)
                return dynamic

        if self.script:
            nxt = self.script.pop(0)
            await self.tracker.record(nxt)
            return nxt

        if self.fallback is not None:
            await self.tracker.record(self.fallback)
            return self.fallback

        raise AssertionError(
            f"ScriptedLLMClient exhausted after {len(self.calls)} calls "
            f"(model={model}). Add more entries to `script`, or set `fallback`."
        )

    async def aclose(self) -> None:
        return None

    # --- Assertions helpers ------------------------------------------------

    def tool_names_offered(self) -> list[str]:
        """Tool names presented to the model on the most recent call."""
        if not self.calls or not self.calls[-1].tools:
            return []
        return [t["function"]["name"] for t in self.calls[-1].tools]

    def temperatures_sent(self) -> list[float | None]:
        return [c.temperature for c in self.calls]


def by_model(
    mapping: dict[str, Sequence[Completion]],
) -> Callable[[str, list[dict[str, Any]]], Completion | None]:
    """Build a responder that serves a separate script per model id.

    Lets one fake drive both sides of a conversation -- agent and simulated
    customer -- which is how the runner is exercised offline.
    """
    queues = {m: list(cs) for m, cs in mapping.items()}

    def responder(model: str, _messages: list[dict[str, Any]]) -> Completion | None:
        queue = queues.get(model)
        if not queue:
            return None
        return queue.pop(0)

    return responder

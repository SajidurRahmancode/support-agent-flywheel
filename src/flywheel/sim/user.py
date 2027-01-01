"""The simulated customer.

Runs on DeepSeek at temperature 1.0 -- deliberately. Repeat trials of the same
scenario must differ, or ``pass^k`` has nothing to measure. Since the agent's own
sampling cannot be varied (Sonnet 5 rejects ``temperature``), the customer is the
only source of conversational variation in the whole harness.

The simulator holds the scenario's hidden facts and reveals them on request. That
is what forces the agent to actually elicit information rather than being handed
a fully-specified ticket.
"""

from __future__ import annotations

from typing import Any, Protocol

from flywheel.agent.prompts import build_user_sim_prompt, strip_end_token, wants_end
from flywheel.config import Settings
from flywheel.llm import Completion
from flywheel.obs import ROLE_CUSTOMER, role_context


class SupportsComplete(Protocol):
    """The slice of the LLM client the simulator needs."""

    async def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = ...,
        temperature: float | None = ...,
        effort: Any = ...,
        max_tokens: int = ...,
    ) -> Completion: ...


class SimulatedCustomer:
    """An LLM playing the customer for one episode."""

    def __init__(
        self,
        *,
        client: SupportsComplete,
        settings: Settings,
        persona: str,
        goal: str,
        hidden_facts: dict[str, str],
    ) -> None:
        self.client = client
        self.settings = settings
        self.system_prompt = build_user_sim_prompt(persona, goal, dict(hidden_facts))
        #: Roles are inverted relative to the agent: the agent's words arrive as
        #: "user" turns, and the customer's own words are "assistant" turns.
        self.messages: list[dict[str, Any]] = []
        self.completions: list[Completion] = []
        self.finished = False

    async def respond(self, agent_message: str) -> str:
        """Reply to the agent, in character."""
        self.messages.append({"role": "user", "content": agent_message})

        with role_context(ROLE_CUSTOMER):
            completion = await self.client.complete(
                model=self.settings.user_sim_model,
                messages=[{"role": "system", "content": self.system_prompt}, *self.messages],
                temperature=self.settings.user_sim_temperature,
                max_tokens=self.settings.user_sim_max_tokens,
            )
        self.completions.append(completion)

        raw = completion.content or ""
        if wants_end(raw):
            self.finished = True

        reply = strip_end_token(raw)
        self.messages.append({"role": "assistant", "content": raw})
        return reply

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.completions)

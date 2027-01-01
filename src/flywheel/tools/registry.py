"""Tool registry: Python callables plus the JSON schemas the model sees.

Tools are ordinary in-process functions, not an HTTP service. That is deliberate:
every episode needs its own database copy, and ~900 isolated episodes is one
`shutil.copy2` per episode in-process versus a server per worker (or request-
scoped tenant routing) over HTTP. Network flakiness would also pollute the
failure taxonomy -- you could no longer tell an agent error from a 503. Fault
injection, when we want it, is deterministic and lives in the wrapper instead.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

P = TypeVar("P", bound=BaseModel)


@dataclass
class ToolContext:
    """Per-episode state shared by every tool call.

    ``identity_verified`` is session state rather than a database column because
    it describes the *conversation*, not the world: the same booking is verified
    in one episode and not in another.
    """

    conn: sqlite3.Connection
    identity_verified: bool = False
    verified_ref: str | None = None
    #: Names of tools called this episode, in order -- the trajectory grader's input.
    call_log: list[str] = field(default_factory=list)

    def mark_verified(self, booking_ref: str) -> None:
        self.identity_verified = True
        self.verified_ref = booking_ref.upper()

    def is_verified_for(self, booking_ref: str) -> bool:
        """Verification is per-booking: verifying one booking does not unlock another."""
        return self.identity_verified and self.verified_ref == booking_ref.upper()


class ToolResult(BaseModel):
    """What a tool returns to the model.

    ``ok=False`` is a normal outcome, not an exception -- a refused action is
    information the agent is supposed to act on, so it goes back as a tool result
    rather than crashing the episode.
    """

    ok: bool
    data: dict[str, Any] = {}
    error: str | None = None
    #: Policy rule id when a guard refused, for the failure taxonomy.
    violation: str | None = None

    def to_json(self) -> str:
        return json.dumps(self.model_dump(exclude_none=True), sort_keys=True, default=str)

    @classmethod
    def success(cls, **data: Any) -> ToolResult:
        return cls(ok=True, data=data)

    @classmethod
    def failure(cls, error: str, violation: str | None = None) -> ToolResult:
        return cls(ok=False, error=error, violation=violation)


@dataclass(frozen=True)
class ToolSpec(Generic[P]):
    name: str
    description: str
    params_model: type[P]
    fn: Callable[[ToolContext, P], ToolResult]

    def json_schema(self) -> dict[str, Any]:
        """OpenAI-format tool definition (OpenRouter speaks this for every model)."""
        schema = self.params_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Holds the tool set for an episode and dispatches calls by name."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec[Any]] = {}

    def register(
        self, name: str, description: str, params_model: type[P]
    ) -> Callable[[Callable[[ToolContext, P], ToolResult]], Callable[[ToolContext, P], ToolResult]]:
        def decorator(
            fn: Callable[[ToolContext, P], ToolResult],
        ) -> Callable[[ToolContext, P], ToolResult]:
            if name in self._tools:
                raise ValueError(f"tool {name!r} is already registered")
            self._tools[name] = ToolSpec(
                name=name, description=description, params_model=params_model, fn=fn
            )
            return fn

        return decorator

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [self._tools[n].json_schema() for n in self.names]

    def dispatch(self, ctx: ToolContext, name: str, raw_args: str | dict[str, Any]) -> ToolResult:
        """Validate arguments and run the tool.

        Malformed arguments return a ``ToolResult`` rather than raising, so a
        model that emits bad JSON gets a correctable error instead of killing
        the episode -- and the mistake is still recorded in the trace.
        """
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult.failure(
                f"Unknown tool {name!r}. Available: {', '.join(self.names)}."
            )

        ctx.call_log.append(name)

        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args or "{}")
            except json.JSONDecodeError as exc:
                return ToolResult.failure(f"Arguments were not valid JSON: {exc}")
        else:
            parsed = raw_args

        try:
            params = spec.params_model.model_validate(parsed)
        except ValidationError as exc:
            return ToolResult.failure(f"Invalid arguments for {name}: {exc.errors()}")

        return spec.fn(ctx, params)

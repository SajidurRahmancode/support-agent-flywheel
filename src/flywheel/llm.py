"""OpenRouter transport, cost accounting, and the on-disk response cache.

Two constraints are enforced structurally here rather than left to discipline:

**Sampling parameters.** Claude Sonnet 5 -- and the whole 4.6+ family -- rejects
``temperature``, ``top_p`` and ``top_k`` with HTTP 400. Rather than remembering
not to send them, :func:`rejects_sampling_params` decides per model and
:func:`complete` drops them, loudly, so a stray ``temperature=0`` cannot turn
900 episodes into 900 identical 400s.

**Spend.** ``COST_CEILING_USD`` aborts the run. A warning that scrolls past at
3 a.m. is not a cost control.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from flywheel.config import Effort, Settings
from flywheel.obs import (
    CostEntry,
    CostLedger,
    current_episode,
    current_role,
    log_extra,
)

log = logging.getLogger(__name__)

#: USD per 1M tokens (input, output). Used only when OpenRouter does not report
#: an exact credit cost on the response.
PRICING: dict[str, tuple[float, float]] = {
    "anthropic/claude-sonnet-5": (2.00, 10.00),
    "anthropic/claude-sonnet-5:batch": (1.00, 5.00),
    "anthropic/claude-opus-5": (5.00, 25.00),
    "deepseek/deepseek-chat-v3.1": (0.25, 0.95),
    "deepseek/deepseek-chat-v3-0324": (0.25, 1.00),
    "deepseek/deepseek-chat": (0.26, 1.03),
    "deepseek/deepseek-v4.1-flash": (0.13, 0.59),
    "deepseek/deepseek-v4.1-flash-1214": (0.15, 0.60),
    "deepseek/deepseek-v4.1-flash-1214:batch": (0.05, 0.15),
    "deepseek/deepseek-v4.1-flash-1017": (0.04, 0.30),
    "deepseek/deepseek-v4-flash": (0.09, 0.18),
    "deepseek/deepseek-v4-pro": (1.30, 2.60),
}

#: Model-id prefixes whose families removed the sampling parameters.
_NO_SAMPLING_PREFIXES: tuple[str, ...] = (
    "anthropic/claude-sonnet-5",
    "anthropic/claude-sonnet-4-6",
    "anthropic/claude-opus-5",
    "anthropic/claude-opus-4-6",
    "anthropic/claude-opus-4-7",
    "anthropic/claude-opus-4-8",
    "anthropic/claude-fable-5",
)


class CostCeilingError(RuntimeError):
    """Raised when accumulated spend crosses the configured ceiling."""


def rejects_sampling_params(model: str) -> bool:
    """True if this model 400s on ``temperature``/``top_p``/``top_k``.

    The agent's run-to-run variance therefore cannot be suppressed at all, which
    is precisely why the project reports ``pass^k`` instead of a single-run
    success rate. The user simulator uses a model that does accept temperature,
    so the conversational variation reruns depend on still exists.
    """
    return model.startswith(_NO_SAMPLING_PREFIXES)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Fall-back cost estimate from the local price table."""
    rates = PRICING.get(model)
    if rates is None:
        log.warning("No price known for %s; reporting 0.0 for this call", model)
        return 0.0
    in_rate, out_rate = rates
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str

    model_config = {"frozen": True}


class Completion(BaseModel):
    """One model response, normalised across providers."""

    content: str | None
    tool_calls: list[ToolCall] = []
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    cached: bool = False

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@dataclass
class CostTracker:
    """Accumulated spend across an eval run, with a hard stop."""

    ceiling_usd: float
    spent_usd: float = 0.0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hits: int = 0
    ledger: CostLedger = field(default_factory=CostLedger, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    async def record(self, c: Completion, *, latency_s: float = 0.0) -> None:
        async with self._lock:
            episode = current_episode()
            self.ledger.record(
                CostEntry(
                    model=c.model or "unknown",
                    role=current_role(),
                    scenario_id=episode[0] if episode else "-",
                    trial=episode[1] if episode else -1,
                    prompt_tokens=c.prompt_tokens,
                    completion_tokens=c.completion_tokens,
                    cost_usd=c.cost_usd,
                    cached=c.cached,
                    latency_s=latency_s,
                )
            )
            self.calls += 1
            if c.cached:
                self.cache_hits += 1
                log.debug(
                    "%-8s %-34s cache hit", current_role(), c.model,
                    extra=log_extra(event="llm_cache_hit", model=c.model),
                )
                return
            self.spent_usd += c.cost_usd
            self.prompt_tokens += c.prompt_tokens
            self.completion_tokens += c.completion_tokens
            log.debug(
                "%-8s %-34s in=%-6d out=%-5d $%.6f %.2fs  (run total $%.4f)",
                current_role(), c.model, c.prompt_tokens, c.completion_tokens,
                c.cost_usd, latency_s, self.spent_usd,
                extra=log_extra(
                    event="llm_call", model=c.model, prompt_tokens=c.prompt_tokens,
                    completion_tokens=c.completion_tokens, cost_usd=c.cost_usd,
                    latency_s=latency_s, run_total_usd=self.spent_usd,
                ),
            )
            if self.spent_usd >= self.ceiling_usd:
                log.error(
                    "spend ceiling reached: $%.4f of $%.2f after %d calls -- aborting",
                    self.spent_usd, self.ceiling_usd, self.calls,
                    extra=log_extra(event="cost_ceiling", spent_usd=self.spent_usd),
                )
                raise CostCeilingError(
                    f"Spend ${self.spent_usd:.2f} reached the ceiling of "
                    f"${self.ceiling_usd:.2f} after {self.calls} calls. "
                    "Raise COST_CEILING_USD deliberately, or narrow the suite."
                )

    def summary(self) -> str:
        return (
            f"${self.spent_usd:.4f} over {self.calls} calls "
            f"({self.cache_hits} cached), "
            f"{self.prompt_tokens:,} in / {self.completion_tokens:,} out"
        )


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


def cache_key(model: str, messages: list[dict[str, Any]], **params: Any) -> str:
    """Stable hash of everything that affects a response."""
    blob = json.dumps(
        {"model": model, "messages": messages, "params": params},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ResponseCache:
    """Content-addressed cache so unchanged re-runs cost nothing.

    Scoped to development: it makes iterating on scenario wording or the grader
    free. A real measurement sweep should start from a cold cache -- re-running
    the same scenario from cache would not be an independent trial, and feeding
    identical responses into ``pass^k`` would fabricate perfect reliability.
    """

    def __init__(self, directory: Path, enabled: bool = True) -> None:
        self.dir = directory
        self.enabled = enabled
        if enabled:
            directory.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> Completion | None:
        if not self.enabled:
            return None
        path = self.dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return Completion.model_validate(payload).model_copy(update={"cached": True})

    def put(self, key: str, completion: Completion) -> None:
        if not self.enabled:
            return
        path = self.dir / f"{key}.json"
        path.write_text(
            json.dumps(completion.model_dump(), sort_keys=True), encoding="utf-8"
        )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_RETRYABLE = (RateLimitError, APIConnectionError)


class LLMClient:
    """Thin async wrapper over the OpenAI-compatible OpenRouter endpoint."""

    def __init__(self, settings: Settings, tracker: CostTracker | None = None) -> None:
        self.settings = settings
        self.tracker = tracker or CostTracker(ceiling_usd=settings.cost_ceiling_usd)
        self.cache = ResponseCache(settings.abs_cache_dir(), settings.llm_cache_enabled)
        self._client = AsyncOpenAI(
            api_key=settings.require_api_key(),
            base_url=settings.openrouter_base_url,
            default_headers={
                # OpenRouter attribution headers.
                "HTTP-Referer": settings.openrouter_app_url,
                "X-Title": settings.openrouter_app_title,
            },
        )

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
        """One chat completion, cached and cost-accounted.

        ``temperature`` is dropped for models that reject it. Callers may pass it
        unconditionally; the client decides whether it is legal for the model.
        """
        params: dict[str, Any] = {"max_tokens": max_tokens}

        if temperature is not None:
            if rejects_sampling_params(model):
                log.debug(
                    "Dropping temperature=%s for %s: this model family removed the "
                    "sampling parameters and returns HTTP 400 if they are sent.",
                    temperature,
                    model,
                )
            else:
                params["temperature"] = temperature

        extra_body: dict[str, Any] = {}
        if effort is not None:
            # OpenRouter's unified reasoning control; maps to the provider's
            # own effort parameter.
            extra_body["reasoning"] = {"effort": effort}
        if tools:
            params["tools"] = tools
            params["tool_choice"] = "auto"

        key = cache_key(model, messages, **params, **extra_body)
        hit = self.cache.get(key)
        if hit is not None:
            await self.tracker.record(hit, latency_s=0.0)
            return hit

        started = time.perf_counter()
        try:
            completion = await self._call(
                model=model, messages=messages, params=params, extra_body=extra_body
            )
        except Exception as exc:
            log.warning(
                "%-8s %-34s call failed: %s: %s",
                current_role(), model, type(exc).__name__, exc,
                extra=log_extra(event="llm_error", model=model, error=type(exc).__name__),
            )
            raise
        latency = time.perf_counter() - started

        self.cache.put(key, completion)
        await self.tracker.record(completion, latency_s=latency)
        return completion

    @retry(
        retry=retry_if_exception_type(_RETRYABLE),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    async def _call(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        params: dict[str, Any],
        extra_body: dict[str, Any],
    ) -> Completion:
        try:
            resp = await self._client.chat.completions.create(
                model=model,
                messages=messages,  # type: ignore[arg-type]
                extra_body={**extra_body, "usage": {"include": True}},
                **params,
            )
        except APIStatusError as exc:
            # 400s are not retryable and are almost always a parameter the model
            # does not accept -- surface the body, which names the field.
            if exc.status_code == 400:
                raise RuntimeError(
                    f"{model} rejected the request (400). Response: {exc.response.text}"
                ) from exc
            raise

        choice = resp.choices[0]
        usage = resp.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        # Prefer OpenRouter's exact credit cost; fall back to the price table.
        reported = getattr(usage, "cost", None) if usage else None
        cost = (
            float(reported)
            if isinstance(reported, int | float)
            else estimate_cost_usd(model, prompt_tokens, completion_tokens)
        )

        return Completion(
            content=choice.message.content,
            tool_calls=[
                ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
                for tc in (choice.message.tool_calls or [])
                if tc.type == "function"
            ],
            finish_reason=choice.finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            model=resp.model or model,
        )

    async def aclose(self) -> None:
        await self._client.close()

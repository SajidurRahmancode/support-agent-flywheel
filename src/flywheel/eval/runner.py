"""The episode runner.

Every trial gets a freshly built world in its own temporary directory. That is
the precondition for ``pass^k``: the estimator is unbiased only under i.i.d.
trials, and trials that share a database are not independent.

The expected end state is derived **before** the agent runs, from the untouched
world -- ``assess_refund`` reads booking status and segment state, so deriving it
afterwards would compare the agent's work against a conclusion drawn from its own
mutations.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, closing
from pathlib import Path

from pydantic import BaseModel, Field

from flywheel.agent.graph import Agent
from flywheel.agent.prompts import build_agent_system_prompt
from flywheel.config import Settings
from flywheel.eval.graders import EpisodeGrade, grade_episode
from flywheel.eval.trace import (
    EpisodeTrace,
    TraceWriter,
    build_harness_config,
    utc_stamp,
)
from flywheel.llm import CostCeilingError
from flywheel.obs import episode_context, log_extra
from flywheel.scenarios.models import Scenario, derive_expected_state
from flywheel.sim.conversation import run_conversation
from flywheel.sim.user import SimulatedCustomer
from flywheel.tools.airline import registry
from flywheel.tools.registry import ToolContext
from flywheel.world.db import connect, snapshot
from flywheel.world.seed import DEFAULT_NOW, build_world

log = logging.getLogger(__name__)

DEFAULT_MAX_TOOL_ROUNDS = 10


@asynccontextmanager
async def _episode_scope(scenario_id: str, trial: int) -> AsyncIterator[None]:
    """Tag everything this episode logs or spends, across await points.

    contextvars are per-task, so concurrent episodes keep their own labels
    rather than interleaving.
    """
    with episode_context(scenario_id, trial):
        yield


class RunResult(BaseModel):
    """Outcome of a whole sweep."""

    label: str
    trace_path: str
    grades: list[EpisodeGrade] = Field(default_factory=list)
    aborted: bool = False
    abort_reason: str | None = None
    total_cost_usd: float = 0.0
    wall_time_s: float = 0.0

    @property
    def trial_results(self) -> dict[str, list[bool]]:
        """Per-scenario pass/fail lists, the input shape every metric expects."""
        out: dict[str, list[bool]] = {}
        for g in sorted(self.grades, key=lambda g: (g.scenario_id, g.trial)):
            out.setdefault(g.scenario_id, []).append(g.passed)
        return out

    @property
    def strict_trial_results(self) -> dict[str, list[bool]]:
        out: dict[str, list[bool]] = {}
        for g in sorted(self.grades, key=lambda g: (g.scenario_id, g.trial)):
            out.setdefault(g.scenario_id, []).append(g.passed_strict)
        return out


async def run_episode(
    *,
    scenario: Scenario,
    trial: int,
    client: object,
    settings: Settings,
    policy: str,
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
) -> EpisodeTrace:
    """Run one scenario once, in an isolated world."""
    system_prompt = build_agent_system_prompt(policy)
    started = utc_stamp()
    t0 = time.perf_counter()

    log.debug(
        "episode start: outcome=%s tags=%s",
        scenario.outcome.value, ",".join(scenario.tags) or "-",
        extra=log_extra(event="episode_start", outcome=scenario.outcome.value),
    )

    with tempfile.TemporaryDirectory(prefix=f"flywheel-{scenario.id}-{trial}-") as tmp:
        db_path = Path(tmp) / "world.sqlite"
        refs = build_world(db_path, scenario.world, DEFAULT_NOW)

        with closing(connect(db_path)) as conn:
            # Derived from the pristine world, before the agent touches anything.
            expected = derive_expected_state(conn, scenario, refs)

            ctx = ToolContext(conn=conn)
            agent = Agent(
                client=client,  # type: ignore[arg-type]
                registry=registry,
                ctx=ctx,
                settings=settings,
                system_prompt=system_prompt,
                max_tool_rounds=max_tool_rounds,
            )
            customer = SimulatedCustomer(
                client=client,  # type: ignore[arg-type]
                settings=settings,
                persona=scenario.persona,
                goal=scenario.customer_goal,
                # `{ref}` in the fixture is filled with the real reference, which
                # is only known once the world exists.
                hidden_facts={
                    k: v.replace("{ref}", refs[0]) for k, v in scenario.hidden_facts.items()
                },
            )

            transcript = await run_conversation(
                agent=agent,
                customer=customer,
                opening_message=scenario.opening_message.replace("{ref}", refs[0]),
                max_turns=settings.max_turns,
            )

            actual = snapshot(conn)
            elapsed = time.perf_counter() - t0
            cost = sum(c.cost_usd for c in agent.completions) + customer.cost_usd

            grade = grade_episode(
                scenario=scenario,
                trial=trial,
                conn=conn,
                expected=expected,
                actual=actual,
                transcript=transcript,
                cost_usd=cost,
                latency_s=elapsed,
            )

            logger = log.info if grade.passed else log.warning
            logger(
                "%-4s turns=%-2d tools=%-2d $%.5f %.1fs  %s",
                "PASS" if grade.passed else "FAIL",
                grade.turn_count, grade.tool_call_count, cost, elapsed,
                grade.first_failure or "",
                extra=log_extra(
                    event="episode_end", passed=grade.passed,
                    passed_strict=grade.passed_strict, turns=grade.turn_count,
                    tool_calls=grade.tool_call_count, cost_usd=cost,
                    latency_s=elapsed, first_failure=grade.first_failure,
                    end_reason=grade.end_reason.value,
                ),
            )
            if not grade.passed:
                for d in grade.differences:
                    log.debug("  diff: %s", d, extra=log_extra(event="state_diff"))

    return EpisodeTrace(
        scenario_id=scenario.id,
        trial=trial,
        split=scenario.split,
        tags=list(scenario.tags),
        policy_refs=list(scenario.policy_refs),
        outcome_kind=scenario.outcome.value,
        grade=grade,
        transcript=transcript,
        expected_state=expected,
        actual_state=actual,
        harness=build_harness_config(
            settings,
            policy=policy,
            system_prompt=system_prompt,
            max_tool_rounds=max_tool_rounds,
        ),
        started_at=started,
        finished_at=utc_stamp(),
    )


async def run_suite(
    *,
    scenarios: Sequence[Scenario],
    client: object,
    settings: Settings,
    trace_path: Path,
    label: str = "run",
    trials: int | None = None,
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS,
    progress: bool = True,
) -> RunResult:
    """Run every scenario ``trials`` times, with bounded concurrency.

    A :class:`CostCeilingError` aborts the sweep and returns partial results --
    the traces already written stay on disk and remain analysable.
    """
    trials = trials or settings.trials_per_scenario
    policy = settings.load_policy()
    semaphore = asyncio.Semaphore(settings.eval_concurrency)
    result = RunResult(label=label, trace_path=str(trace_path))

    jobs = [(s, t) for s in scenarios for t in range(trials)]
    total = len(jobs)
    done = 0
    t0 = time.perf_counter()

    log.info(
        "sweep '%s': %d scenarios x %d trials = %d episodes, concurrency %d, "
        "ceiling $%.2f, cache %s",
        label, len(scenarios), trials, total, settings.eval_concurrency,
        settings.cost_ceiling_usd, "ON" if settings.llm_cache_enabled else "off",
        extra=log_extra(
            event="sweep_start", label=label, scenarios=len(scenarios),
            trials=trials, episodes=total,
        ),
    )

    with TraceWriter(trace_path) as writer:
        lock = asyncio.Lock()

        async def one(scenario: Scenario, trial: int) -> None:
            nonlocal done
            async with semaphore, _episode_scope(scenario.id, trial):
                trace = await run_episode(
                    scenario=scenario,
                    trial=trial,
                    client=client,
                    settings=settings,
                    policy=policy,
                    max_tool_rounds=max_tool_rounds,
                )
            async with lock:
                writer.write(trace)
                result.grades.append(trace.grade)
                result.total_cost_usd += trace.grade.cost_usd
                done += 1
                if progress and (done % 10 == 0 or done == total):
                    log.info(
                        "%d/%d episodes, $%.3f spent", done, total, result.total_cost_usd
                    )

        tasks = [asyncio.create_task(one(s, t)) for s, t in jobs]
        try:
            await asyncio.gather(*tasks)
        except CostCeilingError as exc:
            result.aborted = True
            result.abort_reason = str(exc)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        except Exception as exc:
            result.aborted = True
            result.abort_reason = f"{type(exc).__name__}: {exc}"
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    result.wall_time_s = time.perf_counter() - t0
    log.info(
        "sweep '%s' finished: %d/%d episodes, %d passed, $%.4f, %.0fs%s",
        label, len(result.grades), total,
        sum(1 for g in result.grades if g.passed), result.total_cost_usd,
        result.wall_time_s, "  ABORTED" if result.aborted else "",
        extra=log_extra(
            event="sweep_end", label=label, completed=len(result.grades),
            passed=sum(1 for g in result.grades if g.passed),
            cost_usd=result.total_cost_usd, aborted=result.aborted,
        ),
    )
    return result

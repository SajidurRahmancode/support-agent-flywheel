"""Command line interface.

This is the canonical entry point rather than a Makefile, because the project is
developed on Windows where ``make`` is not present. ``Makefile`` exists as a thin
convenience wrapper for CI and Unix contributors; it only forwards to these
commands.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path

from flywheel.analysis.cluster import (
    build_taxonomy,
    flakiest_scenarios,
    policy_coverage,
    violation_frequency,
)
from flywheel.analysis.report import (
    load_iterations,
    plot_iterations,
    render_report,
    save_iteration,
    summarise,
)
from flywheel.config import MissingAPIKeyError, Settings, get_settings
from flywheel.eval.judge import (
    load_labels,
    save_labels,
    split_labels,
    validate_judge,
)
from flywheel.eval.runner import run_suite
from flywheel.eval.tone_fixtures import fixture_labels
from flywheel.eval.trace import default_trace_path, read_traces
from flywheel.obs import setup_logging
from flywheel.scenarios.authored import authored_scenarios
from flywheel.scenarios.generate import generate_scenarios
from flywheel.scenarios.models import Scenario, dump_scenario, load_scenarios

LABELS_PATH = Path("labels/judge_labels.jsonl")


def all_scenarios(settings: Settings) -> list[Scenario]:
    """Authored plus generated, preferring on-disk YAML when it exists."""
    seeds = settings.seeds_dir
    if seeds.exists() and any(seeds.rglob("*.yaml")):
        return load_scenarios(seeds)
    return authored_scenarios() + generate_scenarios()


def _filtered(scenarios: Sequence[Scenario], split: str | None) -> list[Scenario]:
    if split in (None, "all"):
        return list(scenarios)
    return [s for s in scenarios if s.split == split]


def _stratified_sample(scenarios: Sequence[Scenario], limit: int) -> list[Scenario]:
    """Take ``limit`` scenarios spread evenly across required outcomes.

    Scenario ids sort by request type, so a plain head-slice yields a sample
    that is all one outcome kind -- which makes any baseline comparison against
    it meaningless.
    """
    if limit <= 0 or limit >= len(scenarios):
        return list(scenarios)

    buckets: dict[str, list[Scenario]] = {}
    for s in scenarios:
        buckets.setdefault(s.outcome.value, []).append(s)

    picked: list[Scenario] = []
    round_index = 0
    while len(picked) < limit:
        added = False
        for key in sorted(buckets):
            if round_index < len(buckets[key]) and len(picked) < limit:
                picked.append(buckets[key][round_index])
                added = True
        if not added:
            break
        round_index += 1
    return sorted(picked, key=lambda s: s.id)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_scenarios_build(args: argparse.Namespace) -> int:
    """Render authored + generated scenarios to YAML."""
    settings = get_settings()
    scenarios = authored_scenarios() + generate_scenarios()
    target = settings.seeds_dir

    written = 0
    for scenario in scenarios:
        dump_scenario(scenario, target / scenario.split / f"{scenario.id}.yaml")
        written += 1

    reread = load_scenarios(target)
    print(f"Wrote {written} scenarios to {target}")
    print(f"Re-read {len(reread)} from disk (round-trip check)")
    print(f"  tune    : {sum(1 for s in reread if s.split == 'tune')}")
    print(f"  holdout : {sum(1 for s in reread if s.split == 'holdout')}")
    return 0


def cmd_scenarios_list(args: argparse.Namespace) -> int:
    """Show the suite's shape, including the measurement floor."""
    from flywheel.eval.graders import degenerate_baselines

    settings = get_settings()
    scenarios = _filtered(all_scenarios(settings), args.split)

    by_outcome: dict[str, int] = {}
    by_section: dict[str, int] = {}
    for s in scenarios:
        by_outcome[s.outcome.value] = by_outcome.get(s.outcome.value, 0) + 1
        for ref in s.policy_refs or ["(untagged)"]:
            by_section[ref] = by_section.get(ref, 0) + 1

    print(f"{len(scenarios)} scenarios (split={args.split or 'all'})\n")
    print("By required outcome:")
    for k, v in sorted(by_outcome.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s} {v:4d}  ({v / len(scenarios):.0%})")
    print("\nBy policy section:")
    for k, v in sorted(by_section.items()):
        print(f"  {k:10s} {v:4d}")
    print("\nDegenerate baselines (what a policy-free agent scores on db-state):")
    for name, share in sorted(degenerate_baselines(scenarios).items(), key=lambda kv: -kv[1]):
        print(f"  {name:26s} {share:.1%}")
    print("\nAny real score must be read against the highest of these.")
    return 0


async def _run(args: argparse.Namespace, settings: Settings) -> int:
    from flywheel.llm import LLMClient

    scenarios = _filtered(all_scenarios(settings), args.split)
    if args.limit:
        # Stratified, not a head-slice. Scenario ids sort by request type, so
        # `--limit 20` used to return twenty consecutive goodwill/transfer cases
        # -- all of them escalations. The run scored a perfect 1.000 and so did
        # the always-escalate baseline, which is a useless measurement dressed
        # up as a great one.
        scenarios = _stratified_sample(scenarios, args.limit)
    if not scenarios:
        print(f"No scenarios matched split={args.split!r}", file=sys.stderr)
        return 2

    trials = args.trials or settings.trials_per_scenario
    episodes = len(scenarios) * trials
    print(
        f"Running {len(scenarios)} scenarios x {trials} trials = {episodes} episodes\n"
        f"  agent     : {settings.agent_model} (effort={settings.agent_effort})\n"
        f"  customer  : {settings.user_sim_model} (temperature={settings.user_sim_temperature})\n"
        f"  ceiling   : ${settings.cost_ceiling_usd:.2f}\n"
        f"  cache     : {'ON — NOT a valid measurement run' if settings.llm_cache_enabled else 'off'}\n"
    )

    if settings.llm_cache_enabled and not args.allow_cache:
        print(
            "Refusing to run a measurement sweep with the response cache enabled.\n"
            "A cache hit is not an independent trial, so pass^k over cached episodes\n"
            "would report fabricated reliability. Set LLM_CACHE_ENABLED=false, or pass\n"
            "--allow-cache if this is a development run you will not report.",
            file=sys.stderr,
        )
        return 2

    client = LLMClient(settings)
    trace_path = default_trace_path(settings.abs_runs_dir(), args.label)
    log_path = trace_path.with_suffix(".log.jsonl")
    setup_logging(settings.log_level, jsonl_path=log_path)
    try:
        result = await run_suite(
            scenarios=scenarios,
            client=client,
            settings=settings,
            trace_path=trace_path,
            label=args.label,
            trials=trials,
        )
    finally:
        await client.aclose()

    print(f"\nTraces: {result.trace_path}")
    print(f"Log:    {log_path}")
    print()
    # Attributed breakdown: which component, which model, which scenarios.
    print(client.tracker.ledger.report())
    print(f"\nWall time: {result.wall_time_s:.0f}s")
    if result.aborted:
        print(f"ABORTED: {result.abort_reason}", file=sys.stderr)

    traces = list(read_traces(trace_path))
    record = summarise(
        iteration=args.iteration,
        label=args.label,
        traces=traces,
        scenarios=scenarios,
        split=args.split or "all",
        fix_applied=args.fix,
    )
    out = save_iteration(record, settings.repo_root / "reports")
    print()
    print(record.summary())
    print(f"\nIteration record: {out}")
    return 1 if result.aborted else 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = get_settings()
    try:
        settings.require_api_key()
    except MissingAPIKeyError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return asyncio.run(_run(args, settings))


def cmd_analyse(args: argparse.Namespace) -> int:
    """Failure taxonomy and reliability breakdown for a trace file."""
    path = Path(args.traces)
    if not path.exists():
        print(f"No such trace file: {path}", file=sys.stderr)
        return 2

    traces = list(read_traces(path))
    if not traces:
        print("Trace file is empty", file=sys.stderr)
        return 2

    taxonomy = build_taxonomy(traces)
    print(f"{taxonomy.total_episodes} episodes, pass rate {taxonomy.pass_rate:.1%}\n")
    print(taxonomy.as_markdown())

    flaky = flakiest_scenarios(traces)
    if flaky:
        print("\nFlakiest scenarios (mixed outcomes across repeats):")
        print("These are reliability problems, not capability gaps — the agent can")
        print("do them, just not dependably. This is what pass^k penalises.\n")
        for sid, passes, total in flaky:
            print(f"  {sid:52s} {passes}/{total}")

    violations = violation_frequency(traces)
    if violations:
        print("\nAttempted policy violations (guards refused these):")
        for rule, count in violations.most_common():
            print(f"  {rule:34s} {count}")

    print("\nPolicy section coverage:")
    for section, counts in policy_coverage(traces).items():
        total = counts["passed"] + counts["failed"]
        print(f"  {section:12s} {counts['passed']:4d}/{total:4d} passed")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Regenerate the chart and markdown report from committed iterations."""
    settings = get_settings()
    reports = settings.repo_root / "reports"
    records = load_iterations(reports, split=args.split)
    if not records:
        print(
            f"No iteration records for split={args.split!r} in {reports}.\n"
            "Run `flywheel eval` first.",
            file=sys.stderr,
        )
        return 2

    chart = plot_iterations(records, reports / "iteration_chart.png")

    traces_path = Path(args.traces) if args.traces else None
    taxonomy = (
        build_taxonomy(list(read_traces(traces_path)))
        if traces_path and traces_path.exists()
        else build_taxonomy([])
    )

    markdown = render_report(records, taxonomy, chart_path=chart)
    out = reports / "report.md"
    out.write_text(markdown, encoding="utf-8")

    print(f"Chart:  {chart}")
    print(f"Report: {out}")
    for record in records:
        print()
        print(record.summary())
    return 0


def cmd_judge_init(args: argparse.Namespace) -> int:
    """Write the starter tone fixtures to the label file."""
    path = get_settings().repo_root / LABELS_PATH
    if path.exists() and not args.force:
        print(f"{path} already exists; pass --force to overwrite", file=sys.stderr)
        return 2

    labels = fixture_labels()
    save_labels(path, labels)
    splits = split_labels(labels)
    print(f"Wrote {len(labels)} starter labels to {path}")
    for name, group in splits.items():
        positives = sum(1 for label in group if label.label)
        print(f"  {name:6s} {len(group):3d}  ({positives} pass / {len(group) - positives} fail)")
    print(
        "\nThese are AUTHORED FIXTURES, not human labels. validate_judge will refuse\n"
        "to report a citable number from them. Review each one, correct what you\n"
        "disagree with, grow the set to ~50 per class, and set provenance to 'human'."
    )
    return 0


def cmd_judge_validate(args: argparse.Namespace) -> int:
    """Score the judge against the label file's test split."""
    settings = get_settings()
    path = settings.repo_root / LABELS_PATH
    labels = load_labels(path)
    if not labels:
        print(f"No labels at {path}. Run `flywheel judge init` first.", file=sys.stderr)
        return 2

    splits = split_labels(labels)
    target = splits[args.split]
    if not target:
        print(f"No labels in the {args.split!r} split", file=sys.stderr)
        return 2

    try:
        settings.require_api_key()
    except MissingAPIKeyError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    async def run() -> list[bool]:
        from flywheel.eval.judge import ToneJudge
        from flywheel.llm import LLMClient

        client = LLMClient(settings)
        try:
            judge = ToneJudge(client=client, settings=settings, few_shot=splits["train"])
            verdicts = [await judge.judge(label.transcript) for label in target]
        finally:
            await client.aclose()
        return [v.passed for v in verdicts]

    predictions = asyncio.run(run())
    validation = validate_judge(predictions, target, split=args.split)
    print(validation.report())
    return 0 if validation.citable else 1


def cmd_selftest(args: argparse.Namespace) -> int:
    """Exercise the full pipeline offline with scripted models.

    Verifies the harness, not the agent. Costs nothing and needs no API key.
    """
    from flywheel.testing import ScriptedLLMClient, say

    settings = Settings(
        openrouter_api_key="selftest",
        max_turns=4,
        trials_per_scenario=3,
        eval_concurrency=4,
        llm_cache_enabled=False,
    )
    # Stratify across outcome kinds. Slicing the first N would pick scenarios
    # that sort together -- all goodwill requests, say -- and the do-nothing
    # check would compare 0.0 against 0.0 and prove nothing.
    scenarios = _stratified_sample(_filtered(all_scenarios(settings), "tune"), args.limit)

    # A deliberately useless agent: it refuses everything and never acts. It
    # should score exactly the 'always do nothing' baseline, which is itself a
    # check that the baseline computation is right.
    client = ScriptedLLMClient(
        fallback=say("I'm afraid I can't help with that.\n[END_CONVERSATION]")
    )

    trace_path = settings.abs_runs_dir() / "selftest.jsonl"
    trace_path.unlink(missing_ok=True)

    result = asyncio.run(
        run_suite(
            scenarios=scenarios,
            client=client,
            settings=settings,
            trace_path=trace_path,
            label="selftest",
            trials=3,
            progress=False,
        )
    )

    traces = list(read_traces(trace_path))
    record = summarise(
        iteration=0,
        label="selftest-do-nothing",
        traces=traces,
        scenarios=scenarios,
        split="tune",
        notes="Scripted do-nothing agent. Verifies the harness, not the agent.",
    )
    print(record.summary())
    print()
    print(build_taxonomy(traces).as_markdown())

    expected = record.baselines.get("always_do_nothing", 0.0)
    ok = abs(record.pass_1 - expected) < 1e-9
    print(
        f"Do-nothing agent scored {record.pass_1:.3f}; "
        f"'always_do_nothing' baseline is {expected:.3f}. "
        f"{'MATCH' if ok else 'MISMATCH'}"
    )
    print(f"\n{len(traces)} episodes, ${result.total_cost_usd:.4f} spent (scripted).")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flywheel",
        description="Airline support agent with a deterministic evaluation flywheel.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    scen = sub.add_parser("scenarios", help="scenario suite").add_subparsers(
        dest="subcommand", required=True
    )
    build = scen.add_parser("build", help="render scenarios to YAML")
    build.set_defaults(func=cmd_scenarios_build)
    listing = scen.add_parser("list", help="suite shape and measurement floor")
    listing.add_argument("--split", choices=["tune", "holdout", "all"], default="all")
    listing.set_defaults(func=cmd_scenarios_list)

    ev = sub.add_parser("eval", help="run the suite (spends money)")
    ev.add_argument("--split", choices=["tune", "holdout", "all"], default="tune")
    ev.add_argument("--trials", type=int, default=None)
    ev.add_argument("--limit", type=int, default=None, help="first N scenarios only")
    ev.add_argument("--label", default="run")
    ev.add_argument("--iteration", type=int, default=1)
    ev.add_argument("--fix", default="", help="what changed going into this iteration")
    ev.add_argument(
        "--allow-cache",
        action="store_true",
        help="permit a cached run (development only; not a valid measurement)",
    )
    ev.set_defaults(func=cmd_eval)

    an = sub.add_parser("analyse", help="failure taxonomy for a trace file")
    an.add_argument("traces")
    an.set_defaults(func=cmd_analyse)

    rep = sub.add_parser("report", help="regenerate chart and markdown report")
    rep.add_argument("--split", default="tune")
    rep.add_argument("--traces", default=None, help="trace file for the failure table")
    rep.set_defaults(func=cmd_report)

    judge = sub.add_parser("judge", help="tone judge").add_subparsers(
        dest="subcommand", required=True
    )
    jinit = judge.add_parser("init", help="write starter tone fixtures")
    jinit.add_argument("--force", action="store_true")
    jinit.set_defaults(func=cmd_judge_init)
    jval = judge.add_parser("validate", help="score the judge against labels")
    jval.add_argument("--split", choices=["dev", "test"], default="test")
    jval.set_defaults(func=cmd_judge_validate)

    st = sub.add_parser("selftest", help="run the pipeline offline, no API key")
    st.add_argument("--limit", type=int, default=12)
    st.set_defaults(func=cmd_selftest)

    return parser


def _force_utf8_stdout() -> None:
    """Windows consoles default to cp1252, which mangles the policy's section
    signs into replacement characters. The data is UTF-8 throughout; only the
    console needs persuading."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # Exotic terminals may refuse; the output is still readable.
            with contextlib.suppress(ValueError, OSError):
                reconfigure(encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    _force_utf8_stdout()
    args = build_parser().parse_args(argv)
    setup_logging("DEBUG" if args.verbose else get_settings().log_level)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())

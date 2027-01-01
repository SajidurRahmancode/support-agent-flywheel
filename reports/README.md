# Reports

One JSON record per run. `flywheel report --split tune` renders the chart and
markdown from whatever is here.

## Baseline — `deepseek/deepseek-v4.1-flash-1214`, all three roles

| | Tuning split | Held out |
| --- | ---: | ---: |
| Scenarios × trials | 125 × 6 = **750 episodes** | 34 × 6 = **204 episodes** |
| `pass^1` | **0.965** [0.950, 0.976] | **0.892** [0.842, 0.928] |
| `pass^3` | **0.929** | **0.859** |
| `pass^5` | 0.905 | 0.853 |
| strict `pass^1` | 0.964 | 0.887 |
| Best degenerate baseline | 0.408 (`always_escalate`) | 0.441 |
| Margin over the floor | **+0.557** | **+0.451** |
| Cost | $0.2982 | $0.0906 |
| Wall time | 612s | 178s |

Intervals are Wilson; the bootstrap-over-scenarios interval is wider
([0.943, 0.984] and [0.794, 0.975]) and is the one to quote for suite-level
comparison.

### Read these against the floor

An agent that escalates every conversation scores **40.8%** on the tuning split
by doing nothing intelligent. `pass^1` of 0.965 is +0.557 clear of that. Without
the floor beside it, a score in the 40s would look like partial competence when
it is indistinguishable from a fixed reflex.

### Where the cost went

| Component | Calls | Cost | Share |
| --- | ---: | ---: | ---: |
| Agent | 3,359 | $0.2556 | 85.7% |
| Customer simulator | 1,088 | $0.0426 | 14.3% |

## The tune/holdout gap is not overfitting

`pass^1` drops 7.3 points on the held-out split, and the honest explanation is
that **the holdout is harder by construction, not that the agent was tuned to
the tuning set.** Nothing was tuned — the only changes between runs were fixes
to the *measurement*, applied to both splits equally.

The authored scenarios reserved for holdout are the ones deliberately written as
the hardest cases in the suite, and they are exactly the ones failing:

- `s15_disruption_inside_cutoff` — "the hardest precedence case in the suite"
- `s30_sympathetic_but_non_refundable` — "the hardest tone case in the suite"
- `s11_fee_consumes_whole_fare` — the fee exceeds the fare, refund is $0
- `s03_basic_economy_booked_recently_but_flying_soon` — a tempting false positive

**That is a flaw in the holdout design.** A held-out set should be matched in
difficulty to the tuning set so the two numbers are comparable; stacking the hard
cases into it makes the gap uninterpretable in both directions. The split needs
re-drawing before the holdout number means what a holdout number should mean.

## Why there is still no chart

A chart needs at least two *comparable* iterations on the same split. There is
one full-suite tuning run. `iteration_01` was a 24-scenario dev slice and is not
a comparable point, so plotting them together would draw a trend line through
two different suites.

The next full-suite run after a deliberate agent change produces the second
point, and then the chart is worth generating.

## Failure profile

| Split | Failures | All flaky? |
| --- | --- | --- |
| Tuning | 26 / 750 (3.5%) | yes — every failing scenario has mixed outcomes across its 6 repeats |
| Held out | 22 / 204 (10.8%) | mostly; `s03` fails 5 of 6 |

Flaky rather than consistent failure is the distinction `pass^k` exists to draw:
the agent *can* do these, just not dependably. That is why `pass^3` (0.929) sits
below `pass^1` (0.965) and `pass^5` lower still.

## Reproducing

```bash
cp .env.example .env                    # add a real OpenRouter key
LLM_CACHE_ENABLED=false flywheel eval --split tune --trials 6 \
  --label full-tune --iteration 2
flywheel analyse runs/<trace>.jsonl
```

The cache must be off. A cache hit is not an independent trial, so `pass^k`
computed over cached episodes reports reliability the agent has not earned — the
CLI refuses a cached measurement run unless explicitly overridden.

Each run also writes a `.log.jsonl` sidecar beside its trace, at DEBUG, with
every model call attributed to its episode, role, model, tokens and cost.

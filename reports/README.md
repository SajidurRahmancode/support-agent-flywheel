# Reports

One JSON record per flywheel iteration, committed as it is produced so the chart
is real history rather than a reconstruction from the final run.

## What is here

`iteration_01_tune.json` — the first live measurement. A 24-scenario stratified
slice of the tuning split, 3 trials each, 72 episodes, $0.029 on
`deepseek/deepseek-v4.1-flash-1214`.

| Metric | Value |
| --- | ---: |
| `pass^1` | 0.958 (Wilson [0.885, 0.986]) |
| `pass^3` | 0.875 |
| strict `pass^1` | 0.958 |
| Best degenerate baseline | 0.458 (`always_do_nothing`) |
| Margin over the floor | +0.500 |

**Read that against the floor, not on its own.** An agent that escalates every
conversation scores 41.5% on the full suite by doing nothing intelligent.

**And read it as a slice, not as the suite.** 24 of 125 tuning scenarios, so the
interval is wide. It is not a number to quote as "the" result.

## What is deliberately not here

No success-rate chart yet. A chart needs at least two comparable iterations, and
there is one. Generating it from a single point, or from scripted test fixtures,
would produce something that looks exactly like a real result while being worth
nothing.

## Reproducing

```bash
cp .env.example .env                    # add a real OpenRouter key
LLM_CACHE_ENABLED=false flywheel eval --split tune --limit 24 --trials 3 \
  --label dev --iteration 1
flywheel analyse runs/<trace>.jsonl
flywheel report --split tune
```

The cache must be off. A cache hit is not an independent trial, so `pass^k`
computed over cached episodes reports reliability the agent has not earned.

# Reports

This directory is **intentionally empty of results.**

It is where `flywheel eval` writes `iteration_NN_<split>.json`, and where
`flywheel report` renders `iteration_chart.png` and `report.md`.

No live sweep has been run against real models yet, so there is nothing here. A
chart generated from scripted test fixtures would look exactly like a real
result while being worth nothing, so none has been committed.

To populate it:

```bash
cp .env.example .env                    # add a real OpenRouter key
LLM_CACHE_ENABLED=false flywheel eval --split tune --limit 20 --trials 3 \
  --label iter1 --iteration 1
flywheel report --split tune
```

One record per iteration, committed as you go — that is what makes the chart
real history rather than a reconstruction from the final run.

Read any number here against the degenerate baselines printed beside it. On this
suite an agent that escalates every conversation scores 41.5% on database-state
grading alone.

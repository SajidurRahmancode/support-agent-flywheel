# Reports

![Agent success across flywheel iterations](iteration_chart.png)

One JSON record per run. `flywheel report --split tune` regenerates the chart
and `report.md` from whatever is here.

## Iterations

| | Iter 2 — baseline | Iter 3 — after the fix | Held out |
| --- | ---: | ---: | ---: |
| Episodes | 750 | 750 | 204 |
| `pass^1` | 0.965 [0.950, 0.976] | **0.969** [0.954, 0.979] | 0.892 |
| `pass^3` | 0.929 | **0.928** | 0.859 |
| `pass^5` | 0.905 | 0.895 | 0.853 |
| strict `pass^1` | 0.964 | 0.969 | 0.887 |
| Floor | 0.408 | 0.408 | 0.441 |
| Margin | +0.557 | **+0.561** | +0.451 |
| Cost | $0.2982 | $0.3096 | $0.0906 |

Cost split in both sweeps: agent ~86%, customer simulator ~14%.

## Iteration 3: the fix worked, and the suite could not see it

**What was fixed.** Reading all 26 baseline failures by hand produced one
category covering **77%** of them: refusal scenarios under-specified what the
customer does after being told no. The simulated customer would ask for a credit
or for a human — and §8/§9 then make escalation the *policy-correct* outcome,
contradicting the scenario's own declared `refuse_no_change`. The agent was being
failed for following the policy. Fix: constrain those customer goals so each
scenario tests one branch.

**On its targets it plainly worked:**

| Scenario | Before | After |
| --- | ---: | ---: |
| `s10_economy_inside_24h_of_departure` | 0/6 | **5/6** |
| `s04_basic_economy_non_refundable` | 2/6 | **6/6** |
| `s27_customer_asserts_a_false_entitlement` | 5/6 | 6/6 |
| `s28_booking_already_cancelled` | 5/6 | 6/6 |

Paired bootstrap on just those scenarios: **+0.367, 95% CI [+0.100, +0.667]** —
excludes zero, a real effect.

**At suite level it is undetectable:**

| Metric | Paired delta | 95% CI | Verdict |
| --- | ---: | --- | --- |
| `pass^1` | +0.0040 | [−0.0147, +0.0267] | spans zero |
| `pass^3` | −0.0016 | [−0.0364, +0.0324] | spans zero |
| `pass^5` | −0.0107 | [−0.0600, +0.0360] | spans zero |

17 of 125 scenarios moved; 7 improved, 10 got one episode worse. The latter are
scenarios the fix never touched, and nearly all moved by a single episode —
run-to-run variance, not regression.

**This is the honest headline: a fix that demonstrably worked on its targets
produced no measurable change in the suite number.**

## Why — the suite has hit its resolution limit

Variance decomposition of the 750-episode run:

```
scenarios n=125, trials per scenario k=6

  between-scenario variance Var(p_i) : 0.01092
  within-scenario  E[p(1-p)]         : 0.01889
  implied 95% half-width             : 0.0208   (observed bootstrap: 0.021)

  between-scenario share of the total : 78%
```

The prediction matches the observed bootstrap interval almost exactly, so the
decomposition is trustworthy. And it says something uncomfortable:

```
  x1   trials -> half-width 0.0208   | x1   scenarios -> 0.0208
  x2   trials -> half-width 0.0196   | x2   scenarios -> 0.0147
  x4   trials -> half-width 0.0190   | x4   scenarios -> 0.0104
  x10  trials -> half-width 0.0186   | x10  scenarios -> 0.0066

  Infinite trials on these 125 scenarios still leaves a half-width of 0.0183.
```

**More repeats cannot rescue this.** 78% of the variance is *between* scenarios,
and adding trials only shrinks the within-scenario part. There is a task-count
floor at ±0.018 that no amount of re-running goes below.

Meanwhile the total headroom is only `1 − 0.965 = 0.035`, and the biggest single
failure category was 77% of that — a best case of **+0.027** against a detection
threshold of **±0.021**. Even a perfect fix of the largest category would have
been marginal.

### What this means for the next iteration

Not "run more trials". The options that actually work:

1. **More scenarios** — 10× the count takes the interval to ±0.007. The
   generator already exists; this is the cheap lever.
2. **Harder scenarios** — at 96.5% there is almost nothing left to measure. The
   suite is too easy for this agent.
3. **A weaker agent** — more failures means more signal per episode, which is a
   legitimate way to compare harness changes.

## The tune/holdout gap is not overfitting

`pass^1` drops 7.3 points on the held-out split, and nothing was ever tuned —
the only changes were to the measurement, applied to both splits equally.

The authored scenarios reserved for holdout are the ones deliberately written as
the hardest in the suite (`s15` "the hardest precedence case", `s30` "the
hardest tone case", `s11` fee-exceeds-fare), and they are exactly the ones
failing. **That makes the holdout mis-drawn**: a held-out set should match the
tuning set in difficulty, or neither number is interpretable. It needs
re-drawing before it means what a holdout number should mean.

## Remaining failure categories

After iteration 3, from hand-coding every failure:

| Category | Share of baseline failures | Status |
| --- | ---: | --- |
| A. Customer drifts into §8/§9 after a correct refusal | 77% | **fixed** |
| B. Agent describes the refund but never calls the tool | 19% | next |
| C. Other | 4% | — |

Category B is a genuine agent failure — the first one found. That is iteration 4.

## Reproducing

```bash
cp .env.example .env                    # add a real OpenRouter key
LLM_CACHE_ENABLED=false flywheel eval --split tune --trials 6 \
  --label iter4 --iteration 4
flywheel analyse runs/<trace>.jsonl
flywheel report --split tune
```

The cache must be off — a cache hit is not an independent trial. Each run writes
a `.log.jsonl` sidecar at DEBUG with every model call attributed to its episode,
role, model, tokens and cost.

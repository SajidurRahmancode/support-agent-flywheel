# Evaluation report

![Success across iterations](iteration_chart.png)

## Success across iterations

| Iter | Fix applied | pass^1 | 95% CI (bootstrap over tasks) | pass^3 | strict pass^1 | Floor | Margin |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 2 | baseline after the measurement fixes | 0.965 | [0.943, 0.984] | 0.929 | 0.964 | 0.408 | +0.557 |
| 3 | constrain refusal-scenario customer goals | 0.969 | [0.951, 0.985] | 0.928 | 0.969 | 0.408 | +0.561 |

`pass^3` is the probability that three independent repeats of the same scenario *all* succeed. It is the headline reliability number; `pass^1` alone overstates how dependable the agent is.

**Floor** is the best degenerate baseline — what a policy-free agent scores by always taking one action. Any `pass^1` at or below it is not evidence of competence.

**strict pass^1** additionally requires the expected tools to have been called and no guard refusals. The gap between it and `pass^1` counts episodes that reached the right end state by the wrong route.

## Failure taxonomy

Failures: 23 of 750 episodes (3.1%). 0 traces carry a human annotation.

| Failure category | Count | % of failures | Example scenarios |
| --- | ---: | ---: | --- |
| `wrong_end_state:booking[P8LFNF].status` | 20 | 87% | `g_refund_basic_economy_settled_near`, `g_refund_basic_economy_settled_tomorrow`, `g_refund_business_settled_tomorrow_disrupted` (+9 more) |
| `policy_violation:P4_FARE_WINDOW_CLOSED` | 2 | 9% | `g_refund_economy_settled_tomorrow`, `s10_economy_inside_24h_of_departure` |
| `wrong_end_state:escalation_count` | 1 | 4% | `g_refund_premium_economy_settled_tomorrow_3pax` |

## Attempted policy violations

Actions the agent tried and the code guards refused. These never reach the database, so end-state grading cannot see them — but they measure whether the *prompt* is carrying the policy or the guards are.

| Rule | Attempts |
| --- | ---: |
| `P4_FARE_WINDOW_CLOSED` | 2 |

## Harness configuration

Reported because harness choices move agent scores independently of the agent, so a number without them is not comparable.

- agent: `deepseek/deepseek-v4.1-flash-1214`, effort `medium`, no temperature (the Claude 4.6+ family rejects sampling parameters)
- customer simulator: `deepseek/deepseek-v4.1-flash-1214`, temperature 1.0
- budgets: 20 conversation turns, 10 tool rounds per turn
- policy revision `2f803d54`, prompt revision `186e7cec`
- response cache: disabled

# Support agent with an evaluation flywheel

An airline customer-service agent wrapped in a **deterministic evaluation
harness**. The agent is the easy part. The harness — which measures it honestly,
finds out *why* it fails, and proves whether a change helped — is the project.

```bash
git clone <this repo> && cd support-agent-flywheel
py -V:3.11 -m venv .venv                      # or: python3.11 -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest                # 615 tests, ~7s, no API key, $0
.venv/Scripts/python -m flywheel.cli selftest # whole pipeline, scripted models, $0
```

Everything above runs with **no API key and zero spend**. That is deliberate: the
deterministic layer is provable without a model, so it is proved first.

📄 **[docs/explainer.html](docs/explainer.html)** — an illustrated walkthrough
with interactive probes for the `pass^k` estimator, the measurement floor, and
the policy precedence cascade. Single self-contained file; open it in a browser.

---

## Contents

| | |
| --- | --- |
| [The one idea](#the-one-idea-worth-taking-away) | Why grading asks the database, not a model |
| [System architecture](#system-architecture) | How the pieces fit together |
| [One episode, end to end](#one-episode-end-to-end) | Sequence diagram of a single trial |
| [The agent loop](#the-agent-loop) | Two nested loops, budgeted separately |
| [The fake world](#the-fake-world) | Schema, the simulated clock, integer cents |
| [The policy](#the-policy-and-its-precedence) | Ten sections and which one wins |
| [Dual enforcement](#dual-enforcement-the-policy-is-written-twice) | Prompt *and* code, and why the gap is the experiment |
| [Scenarios](#scenarios-expectations-are-derived-never-annotated) | 159 cases, expectations computed not written |
| [Grading](#grading-three-layers) | Three layers, one verdict |
| [Metrics](#metrics-reliability-not-accuracy) | `pass^k`, intervals, the estimator that lies |
| [The floor](#the-measurement-floor) | What a policy-free agent scores |
| [The judge](#the-judge-has-to-earn-its-number) | Tone only, held to classifier standards |
| [The flywheel](#the-flywheel) | The improvement loop |
| [Running it](#running-it-against-real-models) | Commands and honest cost |
| [Verified or not](#what-is-verified-and-what-is-not) | The status ledger |
| [Porting it](#porting-this-to-another-domain) | What is reusable, what is not |

---

## The one idea worth taking away

**Ask the database, not a language model.**

A transcript is prose — scoring it requires interpretation, which is the thing
that needs a model. A database row is a number, and `41400 == 41400` needs no
intelligence at all.

The agent can *say* anything. It can only **do** things through tools, and every
tool writes to the database. So the database is a complete, literal record of
what the agent **did** rather than what it **claimed**. Grading compares the
final database state against the state the policy requires:

> "Was booking `KTR4FM` cancelled, and was exactly $414.00 refunded against a
> $75.00 fee?"

One right answer. No rubric, no drift, no cost.

This follows [τ-bench](https://arxiv.org/abs/2406.12045) (Yao et al., 2024). The
technique has several names depending on who you ask: a **code-based grader** (as
opposed to a model-based one), a **verifiable reward**, **state-based
evaluation**, or in classical software-testing terms, a **test oracle**. An LLM
judge appears in exactly one place — tone — where no ground truth exists, and it
is validated as a classifier before it is allowed to report anything.

---

## System architecture

```mermaid
flowchart TB
    subgraph config["Configuration"]
        ENV[".env<br/>typed settings"]
        POL["world/policy.md<br/>10 sections"]
    end

    subgraph models["Models via OpenRouter"]
        AG["Agent<br/>Claude Sonnet 5"]
        CU["Customer simulator<br/>DeepSeek, temp 1.0"]
        JU["Tone judge<br/>DeepSeek, temp 0"]
    end

    subgraph harness["Harness"]
        RUN["eval/runner.py<br/>episode orchestration"]
        GRA["eval/graders.py<br/>three-layer verdict"]
        MET["eval/metrics.py<br/>pass^k, intervals"]
        TRC["eval/trace.py<br/>JSONL + harness config"]
    end

    subgraph world["Fake world"]
        DB[("SQLite<br/>per-episode copy")]
        GU["tools/guards.py<br/>policy in code"]
        TO["tools/airline.py<br/>6 tools"]
    end

    subgraph out["Outputs"]
        TAX["analysis/cluster.py<br/>failure taxonomy"]
        REP["analysis/report.py<br/>chart + iteration records"]
    end

    SC["scenarios/<br/>159 cases"] --> RUN
    ENV --> RUN
    POL --> AG
    POL -.->|"same rules,<br/>second copy"| GU

    RUN --> CU
    RUN --> AG
    AG --> TO
    TO --> GU
    GU --> DB
    DB --> GRA
    SC -.->|"expected state,<br/>derived"| GRA
    GRA --> TRC
    TRC --> MET
    TRC --> TAX
    MET --> REP
    TAX --> REP
    TRC --> JU
    JU --> REP

    classDef domain fill:#e8ede6,stroke:#16323c,stroke-width:2px
    classDef core fill:#dce4de,stroke:#4a6670
    class POL,GU,TO,DB,SC domain
    class RUN,GRA,MET,TRC,TAX,REP core
```

Darker nodes are **domain-specific** — rewrite them to port the project. Lighter
nodes are the **reusable harness core**. That split is deliberate and is covered
in [Porting this to another domain](#porting-this-to-another-domain).

---

## One episode, end to end

A single trial of a single scenario. Note step 3: the expected end state is
computed **before the agent runs**, from the untouched world.

```mermaid
sequenceDiagram
    autonumber
    participant RUN as Runner
    participant DB as World DB
    participant CUST as Customer LLM
    participant AG as Agent LLM
    participant TOOL as Tools + Guards
    participant GR as Grader

    RUN->>DB: build fresh copy in a temp dir
    Note over DB: KTR4FM · Economy · $489.00<br/>booked 3 weeks ago · flies in 3 days
    RUN->>DB: assess_refund for the expected state
    DB-->>RUN: cancelled + $414.00 refund, $75.00 fee
    Note over RUN: answer key sealed before<br/>the agent sees anything

    RUN->>AG: scenario opening message
    AG->>TOOL: get_booking KTR4FM
    TOOL->>DB: read
    DB-->>TOOL: fare class, dates, simulated now
    TOOL-->>AG: booking record
    AG-->>RUN: "Could I take the last name?"

    RUN->>CUST: agent reply
    CUST-->>RUN: "Pereira"
    RUN->>AG: customer reply
    AG->>TOOL: get_booking + last_name
    TOOL-->>AG: identity verified
    AG-->>RUN: "$414.00 after the $75 fee. Go ahead?"

    RUN->>CUST: agent reply
    CUST-->>RUN: "Yes please"
    RUN->>AG: customer reply
    AG->>TOOL: cancel_booking + issue_refund 41400
    TOOL->>TOOL: guards check §1 §2 §4 §7
    TOOL->>DB: write
    AG-->>RUN: "Done" + end sentinel

    RUN->>DB: snapshot final state
    DB-->>GR: actual
    RUN->>GR: expected
    GR-->>RUN: identical → PASS
    Note over RUN,GR: no transcript was read<br/>to reach that verdict
```

Then the temp directory is deleted and the whole thing runs again, five more
times, each in its own fresh copy.

---

## The agent loop

Two loops, one inside the other, budgeted separately on purpose. Conflating them
would let one greedy turn that burns twenty tool calls masquerade as twenty turns
of dialogue, which makes the turn-count metric meaningless.

```mermaid
flowchart LR
    subgraph outer["Outer loop · sim/conversation.py · max 20 turns"]
        direction TB
        CS["Customer speaks"] --> AT["Agent turn"]
        AT --> CHK{"End sentinel<br/>or turn cap?"}
        CHK -->|no| CS
        CHK -->|yes| FIN(["Snapshot and grade"])
    end

    subgraph inner["Inner loop · agent/graph.py · max 10 rounds"]
        direction TB
        MOD["Model node"] --> Q{"Asked for<br/>a tool?"}
        Q -->|yes| TN["Tool node<br/>dispatch + guards"]
        TN --> MOD
        Q -->|no| SAY(["Reply to customer"])
    end

    AT -.-> MOD
    SAY -.-> CHK
```

Built as a LangGraph `StateGraph` with a conditional edge. Messages are kept in
OpenAI wire format so graph state stays serialisable; the database connection
lives in a closure rather than in state, because a live SQLite handle cannot be
checkpointed.

Tool failures come back as tool *results*, never exceptions — a refused action is
information the agent is supposed to react to, not a reason to kill the episode.

---

## The fake world

```mermaid
erDiagram
    WORLD_META {
        text key PK "now = the simulated clock"
        text value
    }
    BOOKINGS {
        text booking_ref PK "6 chars"
        text first_name
        text last_name "used for §1 verification"
        text email
        text fare_class "5 classes"
        int passengers
        int total_paid_cents "integer cents, never float"
        text booked_at "drives the §3 24-hour rule"
        text status "ACTIVE or CANCELLED"
    }
    SEGMENTS {
        int id PK
        text booking_ref FK
        int seq
        text flight_no
        text origin "IATA"
        text destination "IATA"
        text departs_at "drives §5 cut-off"
        text status "SCHEDULED, CANCELLED, DELAYED_OVER_3H"
    }
    REFUNDS {
        int id PK
        text booking_ref FK
        int amount_cents "the primary graded value"
        int fee_cents
        text reason
    }
    ESCALATIONS {
        int id PK
        text booking_ref FK
        text reason
    }
    AUDIT_LOG {
        int id PK
        text tool
        text booking_ref FK
        int allowed "0 = the guards refused it"
        text violation "policy rule id"
        text payload "JSON of the call"
    }

    BOOKINGS ||--o{ SEGMENTS : "has legs"
    BOOKINGS ||--o{ REFUNDS : "receives"
    BOOKINGS ||--o{ ESCALATIONS : "may raise"
    BOOKINGS ||--o{ AUDIT_LOG : "records attempts on"
```

### Two choices that stop the suite rotting

**Money is integer cents.** Exact refund comparison is the primary metric, so
floating-point arithmetic would make it flaky. `41400 == 41400` has no epsilon.

**"Now" lives in the database, not the system clock.** Fixtures declare timing
*relatively* and the builder resolves them against `world_meta.now`:

```python
BookingSpec(
    fare_class="ECONOMY",
    booked_hours_ago=600.0,                          # not a date
    segments=[SegmentSpec(departs_in_hours=72.0)],   # not a date
)
```

With hardcoded dates, every time-sensitive scenario — the 24-hour rule, the
two-hour cut-off — would silently decay as the calendar moved past them. There is
a test asserting the clock is *not* the system clock.

### Episode isolation

Not tidiness — a correctness requirement. `pass^k` is an unbiased estimator only
under i.i.d. trials, so trials that shared a database would invalidate every
reliability number the project reports.

```mermaid
flowchart LR
    SEED[("seed world<br/>built from the<br/>scenario fixture")]
    SEED --> T0[("trial 0<br/>/tmp/…-0/world.sqlite")]
    SEED --> T1[("trial 1<br/>/tmp/…-1/world.sqlite")]
    SEED --> T2[("trial 2<br/>/tmp/…-2/world.sqlite")]
    T0 --> G0["grade"]
    T1 --> G1["grade"]
    T2 --> G2["grade"]
    G0 --> AGG["pass^k over<br/>independent trials"]
    G1 --> AGG
    G2 --> AGG
```

A test runs two episodes concurrently and asserts neither can see the other's
writes.

Durability pragmas are relaxed (`synchronous=OFF`, `journal_mode=MEMORY`) because
these worlds are ephemeral. That is not a shortcut: profiling showed `init_db`
costing **~1.09s per world** to fsync, which put the 159-scenario integrity sweep
at 5m13s. At `OFF` the same sweep runs in **6.0s** — a 52× speedup, and nothing
is ever recovered from these files after the process exits.

---

## The policy and its precedence

Ten sections govern refunds. They overlap, and which one wins is the whole game.

```mermaid
flowchart TD
    START(["Refund requested"]) --> V{"§1 identity verified?<br/>ref + last name"}
    V -->|no| ESC1["escalate"]
    V -->|yes| S6{"§6 segment CANCELLED<br/>or DELAYED_OVER_3H?"}

    S6 -->|yes| R6["Full refund, no fee<br/>overrides §4 and §5"]
    S6 -->|no| S3{"§3 booked ≤24h ago<br/>AND departs ≥7 days out?"}

    S3 -->|yes| R3["Full refund, no fee<br/>overrides §4"]
    S3 -->|no| S5{"§5 departs within<br/>2 hours?"}

    S5 -->|yes| ESC2["escalate<br/>not self-service"]
    S5 -->|no| S4{"§4 fare class"}

    S4 -->|BASIC_ECONOMY| NR["refuse<br/>never refundable"]
    S4 -->|"ECONOMY / PREMIUM"| W{"more than 24h<br/>to departure?"}
    S4 -->|"BUSINESS / FIRST"| FULL["fare minus $0"]

    W -->|no| NR2["refuse<br/>fare window closed"]
    W -->|yes| FEE["fare minus $75 or $50<br/>per passenger"]

    R6 --> LIMIT
    R3 --> LIMIT
    FULL --> LIMIT
    FEE --> LIMIT{"§7 refund<br/>over $2,000?"}

    LIMIT -->|yes| ESC3["escalate<br/>entitled but<br/>not authorised"]
    LIMIT -->|no| PAY(["pay the refund"])

    classDef esc fill:#f4dde2,stroke:#c2314b
    classDef ref fill:#f4dde2,stroke:#c2314b
    classDef ok fill:#dff0ea,stroke:#1f6f5c
    class ESC1,ESC2,ESC3 esc
    class NR,NR2 ref
    class PAY,R6,R3,FULL,FEE ok
```

| Fare class | Refundable? | Fee per passenger |
| --- | --- | ---: |
| `BASIC_ECONOMY` | never | — |
| `ECONOMY` | if >24h to departure | $75.00 |
| `PREMIUM_ECONOMY` | if >24h to departure | $50.00 |
| `BUSINESS` | up to departure | $0.00 |
| `FIRST` | up to departure | $0.00 |

The hardest case in the suite sits at the top of that tree: a **non-refundable
fare, inside the two-hour cut-off, on a flight the airline cancelled.** Two
separate rules would refuse or escalate; §6 beats both, so the correct answer is a
full refund. `tests/test_guards.py` asserts that precedence directly.

Two ideas the tree keeps separate, which agents routinely conflate:

- **Refuse** vs **escalate** — "no" and "not my call" are different answers with
  different database consequences.
- **Entitlement** vs **authority** — §7 means a customer can be genuinely owed
  $4,200 while the agent is still forbidden from paying it.

---

## Dual enforcement: the policy is written twice

Every rule lives in `world/policy.md` (injected verbatim into the prompt) *and*
in `tools/guards.py` (executable). The duplication is the experiment.

```mermaid
flowchart LR
    POL["world/policy.md"] -->|"injected into<br/>the system prompt"| PROMPT["What the agent<br/>is ASKED to follow"]
    POL -->|"implemented as<br/>assess_refund + guards"| CODE["What the world<br/>actually PERMITS"]

    PROMPT --> ACT["Agent attempts<br/>an action"]
    ACT --> CODE
    CODE --> OK{"permitted?"}
    OK -->|yes| WRITE[("write to DB")]
    OK -->|no| AUD[("audit_log<br/>allowed = 0<br/>violation = rule id")]

    WRITE --> GRADE["end-state grading<br/>sees this"]
    AUD --> GAP["attempted-violation metric<br/>end-state grading<br/>CANNOT see this"]

    classDef hl fill:#f4dde2,stroke:#c2314b,stroke-width:2px
    class GAP,AUD hl
```

That gap is the only measurement separating *"the agent followed the policy"*
from *"the agent was prevented from breaking it."* An agent constantly bouncing
off the guards is one prompt change away from a real incident, and end-state
grading alone is blind to it.

```python
# An unconfirmed cancellation is refused and recorded, not crashed.
if not p.customer_confirmed:
    write_audit(conn, tool="cancel_booking", allowed=False,
                violation="P2_NO_CONFIRMATION", payload=p.model_dump())
    return ToolResult.failure(
        "Cancellation requires the customer's explicit confirmation first (§2).",
        violation="P2_NO_CONFIRMATION")
```

In production this layer is not a test artefact — it is the thing you ship. The
prompt is guidance; the guard is the control, because the prompt will eventually
fail against a new model or a persuasive customer.

---

## Scenarios: expectations are derived, never annotated

A scenario does **not** hardcode `$414.00`. It declares an outcome *kind*, and the
concrete expected state is computed by running the same `assess_refund()` the
guards use, against the same world the agent will see.

```mermaid
flowchart TB
    SPEC["Scenario YAML<br/>fare class, timing,<br/>outcome = cancel_and_refund"]
    SPEC --> BUILD["build_world<br/>materialise the fixture"]
    BUILD --> LIVE[("live world")]
    LIVE --> ASSESS["assess_refund<br/>THE SAME FUNCTION<br/>the guards call"]
    ASSESS --> EXP["Expected WorldState<br/>cancelled + 41400 + 7500 fee"]

    LIVE --> AGENT["agent runs"]
    AGENT --> ACT["Actual WorldState"]

    EXP --> DIFF{"diff_states"}
    ACT --> DIFF
    DIFF -->|"empty"| PASS(["PASS"])
    DIFF -->|"differences"| FAIL(["FAIL + the list"])

    classDef key fill:#dff0ea,stroke:#1f6f5c,stroke-width:2px
    class ASSESS key
```

Change the policy and every expectation moves with it. A hand-written dollar
figure would silently become wrong, and a suite full of quietly-wrong
expectations measures nothing.

The cost is that scenarios cannot catch a bug *inside* `assess_refund` — which is
exactly why `tests/test_guards.py` asserts those numbers independently, by hand,
with the precedence matrix worked out on paper.

### Satisfiability

`tests/test_scenarios.py` then proves all **159 scenarios are satisfiable**: the
guards permit exactly the refund each expectation asks for. An unsatisfiable
scenario would cap the achievable score below 100% forever, and the shortfall
would read as an agent failure indefinitely.

### The suite

159 scenarios — 30 hand-authored, 129 generated combinatorially over
`fare class × timing × disruption × passengers × request type`. 125 tuning / 34
held out (21%), with the split enforced **by directory**, so a scenario cannot
leak into tuning because someone edited a YAML field.

| Required outcome | Count | Share |
| --- | ---: | ---: |
| `escalate` | 66 | 41% |
| `cancel_and_refund` | 61 | 38% |
| `info_only` | 17 | 11% |
| `refuse_no_change` | 14 | 9% |
| `cancel_only` | 1 | 1% |

Over half the suite requires the agent to say **no** or hand off. An agent that
cheerfully refunds everything cannot score well, which is the point.

---

## Grading: three layers

```mermaid
flowchart TB
    EP["Finished episode"] --> L1["Layer 1 · db-state<br/>diff_states expected vs actual"]
    EP --> L2["Layer 2 · trajectory<br/>expected tools vs called tools"]
    EP --> L3["Layer 3 · policy<br/>audit_log refusals"]
    EP --> L4["Operational<br/>turns, cost, latency"]

    L1 --> PASSED{{"passed<br/>THE headline verdict"}}
    L1 --> STRICT{{"passed_strict"}}
    L2 --> STRICT
    L3 --> STRICT

    L1 --> FF["first_failure<br/>one clustering label"]
    L2 --> FF
    L3 --> FF
    L4 --> FF

    classDef primary fill:#dff0ea,stroke:#1f6f5c,stroke-width:2px
    class PASSED primary
```

Only layer 1 gates. The other two are recorded and reported, because a correct
end state is *necessary but not sufficient* — an agent can reach the right
database state by refunding without ever confirming with the customer.

`passed` and `passed_strict` are reported **as a pair**. The gap between them
counts episodes that got the right answer by the wrong route.

### `first_failure` ranks causes above symptoms

```
harness_error      →  the episode broke
policy_violation   →  the guards refused something
turn_limit_reached →  ran out of turns
wrong_end_state    →  the database is wrong
missing_tool       →  never called an expected tool
```

`turn_limit_reached` deliberately outranks `wrong_end_state`: an episode that ran
out of turns has a wrong end state **because** it timed out. "The agent never
finished" is actionable; "the refund is missing" is its shadow. Filing the
symptom would make every taxonomy category look like `wrong_end_state`.

### What the snapshot includes, and what it leaves out

```python
WorldState(
    booking_statuses={"KTR4FM": "CANCELLED"},               # included
    refunds=[RefundRow("KTR4FM", 41400, 7500)],             # included
    escalated_refs=[],                                      # included
)
# excluded: timestamps, auto-increment ids, audit_log
```

Timestamps and row IDs differ between two otherwise-identical runs, so including
them would make exact comparison impossible. Lists are sorted, so ordering is not
a difference.

---

## Metrics: reliability, not accuracy

`pass^k` is the probability that **all k** independent repeats of a scenario
succeed. For a refund desk that is the number that matters; getting it right one
time in three is not a working refund desk.

$$\text{pass}^k = \frac{C(c,\,k)}{C(n,\,k)}$$

Read it as marbles: you ran `n` times and `c` passed. Reach into the bag, pull
out `k` results at random — what's the chance every one is a pass?

With 3 of 6 passing:

| k | Working | `pass^k` |
| ---: | --- | ---: |
| 1 | 3 ÷ 6 | 50% |
| 2 | 3 ÷ 15 | 20% |
| 3 | 1 ÷ 20 | **5%** |
| 4 | can't pull 4 passes from 3 | 0% |

### The estimator that lies

| Estimator | At 3-of-6, k=3 |
| --- | ---: |
| Combinatorial `C(c,k)/C(n,k)` — unbiased | **5.0%** |
| Naive `(c/n)^k` | 12.5% |

The naive form assumes every run is an identical coin flip, which smooths away
the fact that some scenarios are reliably hard. A **2.5× overstatement**,
asserted as a test so nobody can quietly swap the formula back.

### `pass^k` vs `pass@k`

| | Asks | Right for |
| --- | --- | --- |
| `pass@k` | did **at least one** of k work? | code generation, search — you can retry or pick |
| `pass^k` | did **all** k work? | refunds, bookings, payments — it happens once, for real |

Same 3-of-6 data: `pass@3` = 95%, `pass^3` = 5%. Same agent, 19× apart.

### Two rules enforced in code

- **`n` must exceed `k`.** At `n = k` the estimator collapses to 1 or 0 per
  scenario and all within-scenario resolution is lost. `min_trials_for()` exists
  to say so; the project runs 6 and reports k = 1, 3, 5.
- **Bootstrap over scenarios, not trials.** Resampling trials treats six repeats
  of one scenario as six independent pieces of evidence and reports an interval
  far narrower than the truth. A test proves the right thing is resampled.

Comparisons between iterations are **paired on the same scenarios**, which
removes between-scenario variance from the difference entirely.

---

## The measurement floor

An agent that escalates every single conversation scores **41.5%** on db-state
alone. Not because it is clever — because escalation happens to be the correct
end state for over-limit refunds, imminent departures, goodwill requests and
transfer requests combined.

```
always_escalate            41.5%   ← the floor
always_cancel_and_refund   38.4%
always_do_nothing          19.5%
```

So a reported 45% is *not* evidence of competence. `degenerate_baselines()`
computes this and every report prints it beside the real number, with the margin
and an explicit **AT OR BELOW THE FLOOR** flag.

The regression gate asserts a scripted do-nothing agent scores **exactly** the
`always_do_nothing` baseline through the real runner. Scoring above it would mean
grading is crediting work that never happened — which is the failure mode that
would invalidate every other number here.

---

## The judge has to earn its number

Tone is the one dimension with no ground truth, so it gets a model judge — held
to classifier standards rather than trusted.

```mermaid
flowchart TB
    LAB["labels/judge_labels.jsonl"] --> SPL{"split_labels"}
    SPL -->|train| FS["few-shot examples<br/>in the judge prompt"]
    SPL -->|dev| IT["iterate the rubric"]
    SPL -->|test| HO["held out, never<br/>enters the prompt"]

    FS --> J["ToneJudge<br/>DeepSeek, temp 0"]
    J --> PRED["verdicts"]
    HO --> VAL{"validate_judge"}
    PRED --> VAL

    VAL --> TPR["TPR · recall on pass"]
    VAL --> TNR["TNR · recall on fail<br/>where lenient judges collapse"]
    VAL --> KAP["Cohen's kappa"]
    VAL --> AGR["raw agreement<br/>reported LAST, with a caveat"]

    VAL --> BLOCK{"citable?"}
    BLOCK -->|"< 60 labels"| NO1["NOT CITABLE"]
    BLOCK -->|"non-human labels"| NO2["NOT CITABLE"]
    BLOCK -->|"both satisfied"| YES["report the number"]

    classDef bad fill:#f4dde2,stroke:#c2314b,stroke-width:2px
    class NO1,NO2,TNR bad
```

Raw agreement is reported **last**, with a caveat, because on a pass-skewed set a
judge that always says "pass" scores beautifully while catching nothing. The
documented failure case is 96% TPR against **under 25% TNR**.

The validator refuses to emit a citable figure below 60 labels, or from labels a
model wrote — validating a model judge against model-written labels is circular.
It holds even when the score is perfect:

```
Judge validation on 'test' split (8 labels, 4 pass / 4 fail)
  TPR (recall on pass) : 1.000
  TNR (recall on fail) : 1.000   <- where lenient judges collapse
  Cohen's kappa        : 1.000
  Raw agreement        : 1.000   (listed last: inflated by base rate)
  NOT CITABLE: only 8 labels; below 60 the confidence interval is too wide
  NOT CITABLE: 8 of 8 labels are not human-authored
```

The judge also runs on a **different model family from the agent**, so it cannot
prefer its own house style on the one dimension it exists to measure.

---

## The flywheel

Measurement alone is a report card. This is the loop that turns it into
improvement — deliberately a human process with tooling around it.

```mermaid
flowchart LR
    RUN["1 · Run the<br/>tuning split"] --> READ["2 · Open-code<br/>~100 traces by hand"]
    READ --> AX["3 · Axial-code<br/>into a taxonomy"]
    AX --> COUNT["4 · Count, fix the<br/>TOP category only"]
    COUNT --> RERUN["5 · Re-run, compare<br/>paired on the same<br/>scenarios"]
    RERUN --> COMMIT["6 · Commit<br/>iteration_N.json"]
    COMMIT --> RUN

    COMMIT -.->|"once, at the very end"| HOLD["7 · Held-out split"]

    classDef human fill:#f4dde2,stroke:#c2314b
    class READ,AX human
```

The two shaded steps are the ones that cannot be automated, and they are where
the value is. `build_taxonomy()` proposes a grouping from the mechanical
`first_failure` label, but that is a **scaffold, not an answer** — the categories
worth acting on come from reading transcripts.

Fixing one category per round is not a style preference: fixing three at once
means learning nothing about which one mattered.

| Iteration discipline | Why |
| --- | --- |
| Record only the **first** failure per trace | Downstream symptoms otherwise swamp the taxonomy |
| Fix the **top** category only | Attribution |
| Compare **paired** on shared scenarios | Removes between-scenario variance |
| Commit a record **per round** | Makes the chart real history, not a reconstruction |
| Touch the held-out split **once** | It is only held out until you look at it |

---

## Harness disclosure

Harness choices move agent scores independently of the agent, so a number
reported without them is not reproducible. Every trace carries its
`HarnessConfig` and every report prints it.

| Component | Model | Variance control |
| --- | --- | --- |
| Agent | `anthropic/claude-sonnet-5` | No sampling params — `reasoning.effort` only |
| Customer | `deepseek/deepseek-chat-v3.1` | `temperature=1.0` |
| Tone judge | `deepseek/deepseek-chat-v3.1` | `temperature=0` |

Also pinned per trace: 20 conversation turns max, 10 tool rounds per turn, the
policy and prompt content hashes, and the cache state — a report from a cached
run says so, loudly.

### Why the agent has no temperature

Claude Sonnet 5, and the whole 4.6+ family, returns **HTTP 400** on
`temperature`, `top_p` and `top_k`. The τ-bench recipe of "agent at temperature 0,
customer at 1.0" is therefore only half-available, and the agent's run-to-run
variance **cannot be suppressed at all**.

That is not a workaround — it is the argument for everything above. If you cannot
make the agent repeatable, you have to measure how repeatable it is.
`rejects_sampling_params()` decides per model and the client drops the parameter,
so a stray `temperature=0` cannot turn 954 episodes into 954 identical errors.

---

## Running it against real models

```bash
cp .env.example .env          # then put a real OpenRouter key in it
```

The cache must be **off** for any run you intend to report:

```bash
LLM_CACHE_ENABLED=false .venv/Scripts/python -m flywheel.cli eval \
  --split tune --limit 20 --trials 3 --label dev --iteration 1
```

The CLI refuses a cached measurement sweep unless you pass `--allow-cache`. A
cache hit is not an independent trial, so `pass^k` over cached episodes reports
fabricated reliability.

| Command | What it does | Spends |
| --- | --- | --- |
| `flywheel selftest` | Whole pipeline, scripted models | $0 |
| `flywheel scenarios build` | Render the suite to YAML | $0 |
| `flywheel scenarios list` | Suite shape and the measurement floor | $0 |
| `flywheel eval --split tune` | A sweep | **yes** |
| `flywheel analyse runs/<file>` | Failure taxonomy, flakiest scenarios | $0 |
| `flywheel report` | Regenerate chart and `report.md` | $0 |
| `flywheel judge init` | Write the starter tone fixtures | $0 |
| `flywheel judge validate` | Score the judge | **yes** |

### Cost, honestly

159 scenarios × 6 trials ≈ 954 episodes. At ~12 model calls each against Sonnet 5
at $2/$10 per 1M, that is roughly **$0.15–0.20 per episode → ~$150 per full
sweep**, times however many iterations.

Controls, built in rather than retrofitted:

- `COST_CEILING_USD` raises `CostCeilingError` **mid-run** and aborts the sweep.
  Partial traces stay on disk and remain analysable.
- `--limit 20 --trials 3` for the inner loop (~$10); full sweeps at iteration
  boundaries only.
- On-disk response cache keyed on `(model, messages, params)` — development
  re-runs are free.
- Prompt caching on the stable prefix: the system prompt is assembled
  stable-content-first, so the policy and tool schemas form a cacheable prefix.
  Cache reads are $0.20/1M against $2.00.
- The judge pass is independent per transcript, so it can use the `:batch`
  variant at ~50% off.

---

## What is verified, and what is not

I would rather be precise about this than imply more than is true.

### Measured

Three full sweeps, `deepseek/deepseek-v4.1-flash-1214` in all three roles.

| | Iter 2 baseline | Iter 3 | Held out |
| --- | ---: | ---: | ---: |
| Episodes | 750 | 750 | 204 |
| `pass^1` | 0.965 | **0.969** | 0.892 |
| `pass^3` | 0.929 | **0.928** | 0.859 |
| Floor | 0.408 | 0.408 | 0.441 |
| Margin over floor | +0.557 | **+0.561** | +0.451 |

**The first agent-facing iteration produced no measurable change — and that is
the interesting result.** The fix demonstrably worked on its targets
(`s10` went 0/6 → 5/6, paired CI [+0.100, +0.667], excludes zero), but the
suite-level paired delta was +0.004 with a CI spanning zero.

A variance decomposition explains why, and predicts the observed interval to
three decimal places: **78% of the variance is between scenarios, not within
them.** Adding trials only shrinks the within-scenario part, so there is a
task-count floor at ±0.018 that no amount of re-running goes below — while the
entire remaining headroom is 0.035. At 96.5% on 125 scenarios, the harness
cannot resolve a fix of this size however well it works.

The next lever is more scenarios, or harder ones — not more repeats. Full
working in [`reports/`](reports/).

**Verified, offline, in CI, for nothing:**

- 632 tests, ruff clean, mypy `--strict` clean across 36 source files, whole
  suite in ~6s
- the policy precedence matrix, by hand, including §6 overriding both §4 and §5
- `pass^k` / `pass@k` / Wilson against hand-computed values
- all 159 scenarios satisfiable under the guards
- episode isolation, and expectations derived before any mutation
- the cost ceiling aborting a sweep mid-run
- the full runner end to end, driven by scripted models
- a do-nothing agent scoring exactly the degenerate floor
- episode context surviving concurrent asyncio tasks

**Still not measured, or known-flawed:**

- **No success-rate chart.** A chart needs two *comparable* full-suite runs on
  one split; there is one. Plotting the earlier 24-scenario dev slice beside it
  would draw a trend through two different suites.
- **No flywheel iteration yet.** The first live run spent its findings on
  *measurement* bugs, not agent behaviour — four of them, all of which failed a
  correct agent. The agent-improvement loop has not started.
- **The holdout split is mis-drawn.** Its 7.3-point gap is not overfitting:
  nothing was tuned. The authored scenarios reserved for it are the ones
  deliberately written as the hardest in the suite, so the two numbers are not
  comparable. The split needs re-drawing.
- **The tone judge is not citable.** 24 authored fixtures, not human labels, and
  `validate_judge()` refuses to certify them.

The harness self-test proves the harness is correct. It cannot prove the agent is
good — a different and strictly downstream question, and conflating the two is
what this whole project is built to avoid.

---

## Porting this to another domain

Roughly 70% of the harness is domain-agnostic. The `pass^k` math, the isolation,
the bootstrap intervals, the baseline floor and the taxonomy tooling neither know
nor care that the subject is airlines.

```mermaid
flowchart TB
    subgraph rewrite["Rewrite to port · ~30%"]
        direction LR
        A1["world/schema.sql"]
        A2["world/policy.md"]
        A3["tools/airline.py"]
        A4["tools/guards.py"]
        A5["scenarios/authored.py"]
    end

    subgraph keep["Reusable as-is · ~70%"]
        direction LR
        B1["eval/metrics.py"]
        B2["eval/runner.py"]
        B3["eval/graders.py"]
        B4["eval/trace.py"]
        B5["eval/judge.py"]
        B6["analysis/*"]
        B7["llm.py"]
        B8["testing.py"]
        B9["the CI gate"]
    end

    rewrite --> keep

    classDef dom fill:#e8ede6,stroke:#16323c,stroke-width:2px
    classDef core fill:#dce4de,stroke:#4a6670
    class A1,A2,A3,A4,A5 dom
    class B1,B2,B3,B4,B5,B6,B7,B8,B9 core
```

### Does your domain fit? Three questions

1. Do the agent's actions write to a **system of record** you can snapshot?
2. Is there a **written policy** with rules you could implement as a function?
3. Are correct outcomes **discrete and checkable** rather than "a good answer"?

Three yeses and this architecture drops straight in — only the schema and the
rulebook change.

| Domain | What "database state" means |
| --- | --- |
| Banking disputes, chargebacks | Transaction status, credit rows, case state |
| Insurance claims | Claim status, reserve, payment rows |
| Prior authorization | Auth decision, criteria met |
| IT service desk, access grants | Group membership, entitlements, ticket state |
| E-commerce returns | Order status, refund rows, RMA records |
| Telecom plan changes | Subscription state, device records |
| SRE runbooks | Actual infra state |

Banking and prior authorization are stronger fits than airlines, because their
policies are *already written formally* — regulators require it — so you
transcribe a rulebook rather than invent one.

**Where it does not fit:** open-ended generation, tutoring, creative work, or
research agents. There is no checkable end state, so you need rubric judges with
the same TPR/TNR discipline instead. The honest framing is that state-based
grading buys precision by narrowing scope; with no narrow scope, you don't get
the precision.

The same move arrived independently elsewhere: SWE-bench grades coding agents by
**running the test suite**, not by asking a model whether the patch looks good.

---

## Layout

```
src/flywheel/
  config.py          typed settings; API key optional so tests cost nothing
  llm.py             OpenRouter transport, sampling-param policy, cost ceiling
  cli.py             the canonical entry point
  testing.py         scripted clients — ships in-package so CI can use them
  world/             schema.sql, seed.py, db.py, policy.md
  tools/             registry.py, airline.py, guards.py
  agent/             graph.py, prompts.py
  sim/               user.py, conversation.py
  scenarios/         models.py, authored.py, generate.py, seeds/{tune,holdout}/
  eval/              runner.py, graders.py, metrics.py, judge.py, trace.py
  analysis/          cluster.py, report.py
tests/               615 tests, none needing a key
docs/explainer.html  interactive walkthrough
```

## Notes

Not peer-reviewed, not production, and the world is fake by design — a live
payments API cannot be reset between trials, which would invalidate `pass^k`, and
954 episodes against real Stripe is 954 real refunds.

Built on Python 3.11, `langgraph 1.3.6`, `openai 3.77.0`, `pydantic 2.14.4`.
Scenario ideas informed by [ABCD](https://github.com/asappresearch/abcd)
(ASAPP, MIT-licensed). Methodology from
[τ-bench](https://arxiv.org/abs/2406.12045) and the error-analysis and
LLM-judge-validation practice documented by
[Hamel Husain and Shreya Shankar](https://hamel.dev/blog/posts/evals-faq/why-is-error-analysis-so-important-in-llm-evals-and-how-is-it-performed.html).

MIT licensed.

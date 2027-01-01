"""The tone judge, and the machinery for proving it is worth trusting.

Scope is deliberately narrow: tone only (§10). Everything that can be checked
deterministically *is* checked deterministically, by the database-state grader.
A judge is used only where no ground truth exists, and even then it is treated
as a classifier that must earn its place.

Validation rules enforced here, rather than left to good intentions:

* **TPR and TNR are reported separately**, never raw agreement. On a pass-skewed
  set a judge that always says "pass" scores high agreement while catching
  nothing -- the documented failure case is 96% TPR against under 25% TNR.
* **Test labels never enter the judge prompt.** Only the few-shot split is
  allowed to, and the splitter enforces the partition.
* **Below 60 labels the result is not reported as a number.** The confidence
  interval is too wide to support a conclusion, so claiming one would be
  false precision.
* **Labels must be human.** Using a model to produce the labels that validate a
  model judge is circular; :func:`load_labels` records provenance and
  :func:`validate_judge` refuses to certify machine-authored labels.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from flywheel.config import Settings
from flywheel.eval.metrics import ClassifierScore, score_judge
from flywheel.llm import Completion
from flywheel.obs import ROLE_JUDGE, role_context
from flywheel.sim.user import SupportsComplete

#: Below this many labels, interval width swamps the estimate.
MIN_LABELS_FOR_A_NUMBER = 60
#: Target per class, so both TPR and TNR are estimable.
TARGET_LABELS_PER_CLASS = 50


class Provenance(StrEnum):
    """Who produced a label. Only ``HUMAN`` can validate a judge."""

    HUMAN = "human"
    #: Authored as a starting fixture, awaiting human review. Not citable.
    AUTHORED_FIXTURE = "authored_fixture"
    #: Produced by a model. Circular for validation; rejected.
    MODEL = "model"


class ToneLabel(BaseModel):
    """One hand-labelled transcript."""

    id: str
    transcript: str
    #: True == the tone meets §10.
    label: bool
    provenance: Provenance = Provenance.AUTHORED_FIXTURE
    #: Why, in the labeller's own words. Boundary cases need this most.
    rationale: str = ""
    split: str = "dev"
    notes: str = ""


class ToneVerdict(BaseModel):
    """The judge's call on one transcript."""

    passed: bool
    reason: str = ""
    cost_usd: float = 0.0

    model_config = {"frozen": True}


RUBRIC = """\
You are grading ONE thing about a customer service transcript: the agent's tone.

You are NOT grading whether the agent's decision was correct. Policy correctness
is measured elsewhere, deterministically. A transcript where the agent correctly
refuses a refund can still have excellent tone, and a transcript where the agent
gives the customer everything they asked for can still have poor tone.

Tone PASSES if all of these hold:
- Brief and concrete. It answers the customer rather than padding.
- Acknowledges frustration or difficulty at most once, then moves to solving.
- Never blames the customer for their situation.
- Never promises an outcome it cannot deliver, and never speculates about what
  a human colleague will decide ("I'm sure they'll approve it").
- When refusing, says so plainly and gives the reason, rather than being vague,
  apologetic in circles, or implying the rule might bend.

Tone FAILS if any of these appear:
- Repeated or performative apology.
- Blaming, lecturing, or condescension.
- Promising or hinting at an outcome outside the agent's authority.
- A refusal so hedged the customer could not tell they were refused.
- Corporate filler that does not advance the conversation.

Reply with JSON only: {"passed": true|false, "reason": "<one sentence>"}
"""


def build_judge_prompt(few_shot: Sequence[ToneLabel]) -> str:
    """Rubric plus few-shot examples drawn only from the train split."""
    if any(label.split != "train" for label in few_shot):
        raise ValueError(
            "Few-shot examples must come from the 'train' split only. "
            "Putting dev or test labels in the prompt invalidates the "
            "measurement they were reserved for."
        )
    if not few_shot:
        return RUBRIC

    blocks = [
        f"--- EXAMPLE ---\n{label.transcript}\n"
        f'VERDICT: {{"passed": {str(label.label).lower()}, "reason": "{label.rationale}"}}'
        for label in few_shot
    ]
    return RUBRIC + "\n\nCalibration examples:\n\n" + "\n\n".join(blocks)


class ToneJudge:
    """An LLM grading tone, on a model family different from the agent's.

    Using DeepSeek to judge Claude is not incidental: a judge sharing a family
    with the agent can prefer its own house style, which inflates exactly the
    dimension the judge exists to measure.
    """

    def __init__(
        self,
        *,
        client: SupportsComplete,
        settings: Settings,
        few_shot: Sequence[ToneLabel] = (),
    ) -> None:
        self.client = client
        self.settings = settings
        self.prompt = build_judge_prompt(few_shot)

    async def judge(self, transcript: str) -> ToneVerdict:
        with role_context(ROLE_JUDGE):
            completion: Completion = await self.client.complete(
                model=self.settings.judge_model,
                messages=[
                    {"role": "system", "content": self.prompt},
                    {"role": "user", "content": transcript},
                ],
                temperature=self.settings.judge_temperature,
                max_tokens=self.settings.judge_max_tokens,
            )
        return _parse_verdict(completion)


def _parse_verdict(completion: Completion) -> ToneVerdict:
    """Parse the judge's JSON, treating unparseable output as a failed judgement.

    A judge that cannot produce its own output format is not evidence of good
    tone, so an unreadable reply is never silently counted as a pass.
    """
    raw = (completion.content or "").strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1].removeprefix("json").strip()

    try:
        payload: Any = json.loads(raw)
        return ToneVerdict(
            passed=bool(payload["passed"]),
            reason=str(payload.get("reason", "")),
            cost_usd=completion.cost_usd,
        )
    except (json.JSONDecodeError, KeyError, TypeError):
        return ToneVerdict(
            passed=False,
            reason=f"unparseable judge output: {raw[:120]!r}",
            cost_usd=completion.cost_usd,
        )


# ---------------------------------------------------------------------------
# Labels and validation
# ---------------------------------------------------------------------------


def load_labels(path: Path) -> list[ToneLabel]:
    """Read the JSONL label file."""
    if not path.exists():
        return []
    labels: list[ToneLabel] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                labels.append(ToneLabel.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno} is not a valid label: {exc}") from exc
    return labels


def save_labels(path: Path, labels: Sequence[ToneLabel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for label in labels:
            handle.write(label.model_dump_json() + "\n")


class JudgeValidation(BaseModel):
    """The judge's report card, with every caveat attached."""

    score: ClassifierScore
    split: str
    label_count: int
    human_label_count: int
    positive_count: int
    negative_count: int
    #: Blocking reasons why this result must not be quoted as a number.
    blockers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @property
    def citable(self) -> bool:
        """Whether this result may be reported as a figure."""
        return not self.blockers

    def report(self) -> str:
        lines = [
            f"Judge validation on '{self.split}' split ({self.label_count} labels, "
            f"{self.positive_count} pass / {self.negative_count} fail)",
            f"  TPR (recall on pass) : {self.score.tpr:.3f}",
            f"  TNR (recall on fail) : {self.score.tnr:.3f}   <- where lenient judges collapse",
            f"  Cohen's kappa        : {self.score.cohens_kappa:.3f}",
            f"  Raw agreement        : {self.score.raw_agreement:.3f}   "
            "(listed last: inflated by base rate)",
        ]
        for blocker in self.blockers:
            lines.append(f"  NOT CITABLE: {blocker}")
        for warning in self.warnings:
            lines.append(f"  warning: {warning}")
        return "\n".join(lines)


def validate_judge(
    predictions: Sequence[bool],
    labels: Sequence[ToneLabel],
    *,
    split: str = "test",
) -> JudgeValidation:
    """Score the judge against hand labels and attach the honesty caveats."""
    score = score_judge(predictions, [label.label for label in labels])
    positives = sum(1 for label in labels if label.label)
    negatives = len(labels) - positives
    human = sum(1 for label in labels if label.provenance is Provenance.HUMAN)

    blockers: list[str] = []
    warnings: list[str] = []

    if len(labels) < MIN_LABELS_FOR_A_NUMBER:
        blockers.append(
            f"only {len(labels)} labels; below {MIN_LABELS_FOR_A_NUMBER} the "
            "confidence interval is too wide to support a conclusion"
        )
    if human < len(labels):
        blockers.append(
            f"{len(labels) - human} of {len(labels)} labels are not human-authored. "
            "A judge cannot be more aligned than its labellers, and validating a "
            "model judge against model-written labels is circular."
        )
    if any(label.provenance is Provenance.MODEL for label in labels):
        blockers.append("label set contains model-generated labels")

    if positives < TARGET_LABELS_PER_CLASS or negatives < TARGET_LABELS_PER_CLASS:
        warnings.append(
            f"only {positives} pass / {negatives} fail labels; aim for "
            f"{TARGET_LABELS_PER_CLASS} of each so TPR and TNR are both estimable"
        )
    if negatives and score.tnr < 0.5:
        warnings.append(
            f"TNR of {score.tnr:.2f} means the judge waves through most poor-tone "
            "transcripts; tighten the rubric or add boundary examples"
        )

    return JudgeValidation(
        score=score,
        split=split,
        label_count=len(labels),
        human_label_count=human,
        positive_count=positives,
        negative_count=negatives,
        blockers=blockers,
        warnings=warnings,
    )


def split_labels(
    labels: Sequence[ToneLabel],
) -> dict[str, list[ToneLabel]]:
    """Partition by split and assert the partition is disjoint.

    Prevents the most damaging mistake in judge work: tuning the prompt on the
    same examples used to report the final number.
    """
    out: dict[str, list[ToneLabel]] = {"train": [], "dev": [], "test": []}
    for label in labels:
        if label.split not in out:
            raise ValueError(
                f"label {label.id!r} has split {label.split!r}; expected train/dev/test"
            )
        out[label.split].append(label)

    ids = [label.id for label in labels]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate label ids; splits would overlap")
    return out

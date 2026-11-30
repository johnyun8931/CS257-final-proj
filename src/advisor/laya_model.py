"""Laya adapter — wrap the typed decision model in the trees' predict shape.

Week 5. Laya (``convaiinnovations/laya``, the ``typed-decisions`` checkpoint) is
the Jev-like "System 1" decision engine the project evaluates against the
Week-4 classical models. This module hides the differences between Laya's real
PyPI API and the rest of the pipeline so Laya is scored on the *identical*
layout as Random Forest / XGBoost (``advisor.metrics.evaluate`` with an
``(n, 4)`` probability matrix in ``advisor.models.ACTIONS`` order).

Three real-API facts, confirmed by loading the published checkpoint and running
a dataset row (not assumed from docs):

1. **questions is a dict, not a list.** ``agent.predict(state, questions)`` wants
   ``questions`` as ``{name: question}``. Our ``data/decisions_v2.jsonl`` stores
   ``questions`` as a one-element list (see ``advisor.state.laya_question``). The
   adapter converts list -> dict under the key ``"action"``.

2. **output shape.** ``result["answers"]["action"]`` carries ``choice`` (top
   label string), ``probabilities`` (a dict keyed by action name, over the
   *legal* options only), and ``answer_confidence`` (= the probability of the
   chosen action). We read ``choice`` for the prediction and map
   ``probabilities`` into an ``(4,)`` ACTIONS-ordered vector with illegal
   actions = 0.0 — the same layout ``advisor.models.apply_mask`` produces for the
   trees, so Brier / ECE are computed on identical inputs.

3. **probabilities already cover only legal actions**, so no masking is needed
   on Laya's side; we still emit the 4-wide zero-filled vector for layout parity.

The heavy deps (``laya`` -> ``torch`` / ``transformers``) are imported lazily so
this module imports everywhere; only constructing a ``LayaAdvisor`` needs them.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .models import ACTIONS

# The published typed-decision checkpoint (model id, HF subfolder). Resolved
# from ``laya.DEFAULT_MODELS["typed-decisions"]`` at load time; duplicated here
# as the documented default so the intent is visible without importing laya.
DEFAULT_MODEL_ID = "convaiinnovations/laya"
DEFAULT_SUBFOLDER = "typed-decisions"

# Key under which the single choice question is placed in the predict() dict.
QUESTION_NAME = "action"

_ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}


# --------------------------------------------------------------------------- #
# Pure helpers (no laya/torch import — unit-tested without the heavy dep)
# --------------------------------------------------------------------------- #
def questions_list_to_dict(
    questions: Sequence[Mapping[str, object]], name: str = QUESTION_NAME
) -> dict[str, dict]:
    """Convert the committed one-element ``questions`` list to the predict dict.

    ``data/decisions_v2.jsonl`` stores ``questions`` as ``[{type: choice, ...}]``
    (``advisor.state.laya_question``); the real ``agent.predict`` wants
    ``{name: {type: choice, ...}}``.
    """
    if not questions:
        raise ValueError("questions is empty; expected exactly one choice question")
    if len(questions) != 1:
        raise ValueError(
            f"expected exactly one choice question, got {len(questions)}"
        )
    return {name: dict(questions[0])}


def legal_actions_from_question(question: Mapping[str, object]) -> list[str]:
    """The legal actions for a row = the ``criteria`` keys of its choice question."""
    criteria = question.get("criteria")
    if not isinstance(criteria, Mapping) or not criteria:
        raise ValueError(f"choice question has no criteria: {question!r}")
    return list(criteria.keys())


def probabilities_to_vector(
    probabilities: Mapping[str, float], legal_actions: Iterable[str]
) -> np.ndarray:
    """Map Laya's per-legal-option probabilities to an ``(4,)`` ACTIONS vector.

    Illegal actions get 0.0; the legal probabilities are placed in their
    ``ACTIONS`` slots and renormalized to sum to 1 (defensive — Laya's already
    do). Raises if a legal action is missing from Laya's output, so a silent
    key mismatch fails loudly rather than scoring on zeros.
    """
    legal = list(legal_actions)
    missing = [a for a in legal if a not in probabilities]
    if missing:
        raise KeyError(
            f"Laya probabilities {dict(probabilities)} missing legal action(s) "
            f"{missing}; cannot build ACTIONS vector"
        )
    vec = np.zeros(len(ACTIONS), dtype=float)
    for action in legal:
        if action not in _ACTION_INDEX:
            raise KeyError(f"unknown action {action!r} not in ACTIONS {ACTIONS}")
        vec[_ACTION_INDEX[action]] = float(probabilities[action])
    total = vec.sum()
    if total <= 0.0:
        # Degenerate: fall back to uniform over the legal set (mirrors apply_mask).
        for action in legal:
            vec[_ACTION_INDEX[action]] = 1.0 / len(legal)
        return vec
    return vec / total


def extract_answer(result: Mapping[str, object], name: str = QUESTION_NAME) -> dict:
    """Pull ``result["answers"][name]`` with a loud error if the shape is off."""
    answers = result.get("answers")
    if not isinstance(answers, Mapping) or name not in answers:
        raise KeyError(
            f"Laya result has no answers[{name!r}]; got keys "
            f"{list(answers) if isinstance(answers, Mapping) else answers!r}. "
            f"Full result: {result!r}"
        )
    answer = answers[name]
    if not isinstance(answer, Mapping):
        raise TypeError(f"answers[{name!r}] is not a mapping: {answer!r}")
    return dict(answer)


def answer_to_prediction(
    answer: Mapping[str, object], legal_actions: Iterable[str]
) -> tuple[str, np.ndarray]:
    """Turn one choice answer into (chosen_action, ACTIONS-ordered proba vector).

    Reads ``choice`` (top label) and ``probabilities`` (dict over legal options).
    The returned vector's argmax is guaranteed to equal ``choice`` for a
    well-formed answer; if they disagree (rare numeric edge) the explicit
    ``choice`` wins as the prediction while the vector is reported as-is.
    """
    if "choice" not in answer:
        raise KeyError(f"choice answer missing 'choice': {answer!r}")
    if "probabilities" not in answer:
        raise KeyError(
            f"choice answer missing 'probabilities': {answer!r}. "
            "Resolve the real probability key and update laya_model."
        )
    choice = str(answer["choice"])
    proba = probabilities_to_vector(answer["probabilities"], legal_actions)
    return choice, proba


def row_state_and_questions(row: Mapping[str, object]) -> tuple[object, dict]:
    """Extract (state, questions-dict) from a committed JSONL row.

    ``state`` is passed through unchanged (Laya accepts the JSON string); the
    list-form ``questions`` is converted to the predict dict.
    """
    if "state" not in row or "questions" not in row:
        raise KeyError(f"row missing 'state'/'questions': {row!r}")
    return row["state"], questions_list_to_dict(row["questions"])


def row_legal_actions(row: Mapping[str, object]) -> list[str]:
    """Legal actions for a committed JSONL row (its question's criteria keys)."""
    return legal_actions_from_question(row["questions"][0])


# --------------------------------------------------------------------------- #
# The advisor (needs laya + model weights)
# --------------------------------------------------------------------------- #
@dataclass
class LayaPrediction:
    action: str
    proba: np.ndarray  # (4,) in ACTIONS order


class LayaAdvisor:
    """Wrap ``laya.load(...).predict(...)`` in the trees' predict/proba shape.

    Construct with :meth:`load` (which pulls the heavy deps + weights). The model
    handle is kept private; callers use :meth:`predict_row` for one JSONL row or
    :meth:`predict` / :meth:`predict_proba` for a batch of rows.
    """

    def __init__(self, agent, *, model_id: str, revision: str | None, laya_version: str):
        self._agent = agent
        self.model_id = model_id
        self.revision = revision
        self.laya_version = laya_version

    @classmethod
    def load(
        cls,
        model_id: str | None = None,
        *,
        subfolder: str | None = None,
        device: str | None = None,
        token: str | None = None,
    ) -> LayaAdvisor:
        """Load the typed-decision checkpoint. Imports laya/torch lazily.

        Defaults to the ``typed-decisions`` variant of ``convaiinnovations/laya``
        resolved from ``laya.DEFAULT_MODELS`` so we track the package's own
        pin rather than hard-coding a revision here.
        """
        import laya  # noqa: PLC0415  (lazy — heavy dep)

        if model_id is None:
            default = laya.DEFAULT_MODELS.get("typed-decisions")
            if default is not None:
                model_id, resolved_sub = default
                if subfolder is None:
                    subfolder = resolved_sub
            else:
                model_id = DEFAULT_MODEL_ID
                subfolder = subfolder or DEFAULT_SUBFOLDER

        agent = laya.load(model_id, subfolder=subfolder, device=device, token=token)
        revision = None
        pinned = getattr(laya, "PINNED_REVISIONS", {})
        if isinstance(pinned, Mapping):
            revision = pinned.get(model_id)
        return cls(
            agent,
            model_id=model_id,
            revision=revision,
            laya_version=getattr(laya, "__version__", "unknown"),
        )

    def predict_row(self, row: Mapping[str, object]) -> LayaPrediction:
        """Predict one committed JSONL row -> (action, ACTIONS-ordered proba)."""
        state, questions = row_state_and_questions(row)
        legal = row_legal_actions(row)
        result = self._agent.predict(state, questions)
        answer = extract_answer(result, QUESTION_NAME)
        action, proba = answer_to_prediction(answer, legal)
        return LayaPrediction(action=action, proba=proba)

    def predict(self, rows: Sequence[Mapping[str, object]]) -> np.ndarray:
        """Chosen-action strings for a batch of rows."""
        return np.array([self.predict_row(r).action for r in rows], dtype=object)

    def predict_proba(self, rows: Sequence[Mapping[str, object]]) -> np.ndarray:
        """``(n, 4)`` ACTIONS-ordered probability matrix for a batch of rows."""
        return np.vstack([self.predict_row(r).proba for r in rows])

    def predict_both(
        self, rows: Sequence[Mapping[str, object]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """One pass over rows -> (y_pred strings, proba (n,4)). Avoids 2x inference."""
        preds = [self.predict_row(r) for r in rows]
        y_pred = np.array([p.action for p in preds], dtype=object)
        proba = np.vstack([p.proba for p in preds]) if preds else np.zeros((0, len(ACTIONS)))
        return y_pred, proba


# --------------------------------------------------------------------------- #
# Dataset helpers shared by eval + fine-tune
# --------------------------------------------------------------------------- #
def load_jsonl_rows(path) -> list[dict]:
    """Read a decisions JSONL file into a list of row dicts."""
    rows: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def reference_action(row: Mapping[str, object]) -> str:
    """The row's reference action: ``expected`` if confident, else argmax(gold).

    Matches ``reference_action`` in the CSV (confident rows store ``expected``;
    near-ties store a ``gold`` distribution whose argmax is the reference action).
    """
    expected = row.get("expected")
    if expected is not None:
        # In the laya-train schema ``expected`` is a list with one answer per
        # question (we have one question). It may also appear as a bare string
        # or a {name: action} mapping; handle all three.
        if isinstance(expected, Mapping):
            return str(next(iter(expected.values())))
        if isinstance(expected, str):
            return expected
        if isinstance(expected, Sequence):
            if not expected:
                raise ValueError(f"row has empty 'expected': {row!r}")
            first = expected[0]
            if isinstance(first, Mapping):
                return str(next(iter(first.values())))
            return str(first)
        return str(expected)
    gold = row.get("gold")
    if not gold:
        raise ValueError(f"row has neither 'expected' nor 'gold': {row!r}")
    dist = gold[0] if isinstance(gold, Sequence) and not isinstance(gold, Mapping) else gold
    return max(dist.items(), key=lambda kv: kv[1])[0]

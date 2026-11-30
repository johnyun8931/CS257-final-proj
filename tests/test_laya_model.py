"""Tests for the Laya adapter (Week 5).

Two tiers, mirroring how the DB tests skip without Postgres:

* **Pure-logic tests** (no ``laya``/weights) exercise the adapter's conversions:
  list->dict questions, probabilities -> ACTIONS vector with illegal slots
  zeroed, answer parsing, and reference-action extraction. These run everywhere
  so CI stays meaningful without the heavy optional dep.

* **Model tests** are guarded behind ``importlib.util.find_spec("laya")`` and
  skip when ``laya`` is not installed, the same pattern as ``@pytest.mark.db``.
"""

from __future__ import annotations

import importlib.util

import pytest

from advisor.laya_model import (
    answer_to_prediction,
    extract_answer,
    legal_actions_from_question,
    load_jsonl_rows,
    probabilities_to_vector,
    questions_list_to_dict,
    reference_action,
    row_legal_actions,
    row_state_and_questions,
)
from advisor.models import ACTIONS

HAS_LAYA = importlib.util.find_spec("laya") is not None


# --------------------------------------------------------------------------- #
# Pure-logic tests (always run)
# --------------------------------------------------------------------------- #
def _choice_question(actions):
    return {
        "type": "choice",
        "instructions": "pick one",
        "criteria": {a: f"do {a}" for a in actions},
    }


def test_questions_list_to_dict_uses_action_key():
    q = _choice_question(["CREATE", "NO-OP"])
    out = questions_list_to_dict([q])
    assert set(out) == {"action"}
    assert out["action"] == q
    # a copy, not the same object (caller can't mutate our input)
    assert out["action"] is not q


def test_questions_list_to_dict_rejects_bad_length():
    with pytest.raises(ValueError):
        questions_list_to_dict([])
    with pytest.raises(ValueError):
        questions_list_to_dict(
            [_choice_question(["CREATE", "NO-OP"]), _choice_question(["KEEP", "DROP"])]
        )


def test_legal_actions_from_question():
    q = _choice_question(["KEEP", "DROP"])
    assert legal_actions_from_question(q) == ["KEEP", "DROP"]
    with pytest.raises(ValueError):
        legal_actions_from_question({"type": "choice"})


def test_probabilities_to_vector_absent_state():
    # absent index -> legal {CREATE, NO-OP}; illegal {KEEP, DROP} must be 0.
    vec = probabilities_to_vector({"CREATE": 0.7, "NO-OP": 0.3}, ["CREATE", "NO-OP"])
    assert vec.shape == (len(ACTIONS),)
    idx = {a: i for i, a in enumerate(ACTIONS)}
    assert vec[idx["CREATE"]] == pytest.approx(0.7)
    assert vec[idx["NO-OP"]] == pytest.approx(0.3)
    assert vec[idx["KEEP"]] == 0.0
    assert vec[idx["DROP"]] == 0.0
    assert vec.sum() == pytest.approx(1.0)


def test_probabilities_to_vector_present_state():
    vec = probabilities_to_vector({"KEEP": 0.2, "DROP": 0.8}, ["KEEP", "DROP"])
    idx = {a: i for i, a in enumerate(ACTIONS)}
    assert vec[idx["CREATE"]] == 0.0
    assert vec[idx["NO-OP"]] == 0.0
    assert vec[idx["KEEP"]] == pytest.approx(0.2)
    assert vec[idx["DROP"]] == pytest.approx(0.8)
    assert vec.sum() == pytest.approx(1.0)


def test_probabilities_to_vector_renormalizes():
    vec = probabilities_to_vector({"CREATE": 0.3, "NO-OP": 0.3}, ["CREATE", "NO-OP"])
    assert vec.sum() == pytest.approx(1.0)


def test_probabilities_to_vector_missing_legal_action_raises():
    with pytest.raises(KeyError):
        probabilities_to_vector({"CREATE": 1.0}, ["CREATE", "NO-OP"])


def test_probabilities_to_vector_degenerate_falls_back_uniform():
    vec = probabilities_to_vector({"CREATE": 0.0, "NO-OP": 0.0}, ["CREATE", "NO-OP"])
    idx = {a: i for i, a in enumerate(ACTIONS)}
    assert vec[idx["CREATE"]] == pytest.approx(0.5)
    assert vec[idx["NO-OP"]] == pytest.approx(0.5)


def test_extract_answer_and_answer_to_prediction():
    result = {
        "answers": {
            "action": {
                "type": "choice",
                "choice": "NO-OP",
                "probabilities": {"CREATE": 0.344, "NO-OP": 0.656},
                "answer_confidence": 0.656,
            }
        }
    }
    answer = extract_answer(result)
    action, proba = answer_to_prediction(answer, ["CREATE", "NO-OP"])
    assert action == "NO-OP"
    idx = {a: i for i, a in enumerate(ACTIONS)}
    assert proba[idx["NO-OP"]] == pytest.approx(0.656)
    assert proba[idx["KEEP"]] == 0.0
    assert proba.argmax() == idx["NO-OP"]


def test_extract_answer_missing_shape_raises():
    with pytest.raises(KeyError):
        extract_answer({"answers": {}})
    with pytest.raises(KeyError):
        extract_answer({})


def test_answer_to_prediction_missing_probabilities_raises():
    with pytest.raises(KeyError):
        answer_to_prediction({"choice": "CREATE"}, ["CREATE", "NO-OP"])


def test_row_state_and_questions_and_legal_actions():
    row = {
        "state": '{"table": "orders"}',
        "questions": [_choice_question(["CREATE", "NO-OP"])],
    }
    state, questions = row_state_and_questions(row)
    assert state == row["state"]
    assert set(questions) == {"action"}
    assert row_legal_actions(row) == ["CREATE", "NO-OP"]


def test_reference_action_from_gold_argmax():
    row = {"gold": [{"CREATE": 0.60103, "NO-OP": 0.39897}]}
    assert reference_action(row) == "CREATE"


def test_reference_action_from_expected_string():
    assert reference_action({"expected": "DROP"}) == "DROP"


def test_reference_action_from_expected_list():
    # laya-train schema stores expected as a one-element list.
    assert reference_action({"expected": ["NO-OP"]}) == "NO-OP"


def test_reference_action_from_expected_mapping():
    assert reference_action({"expected": {"action": "KEEP"}}) == "KEEP"


def test_reference_action_requires_label():
    with pytest.raises(ValueError):
        reference_action({})


# --------------------------------------------------------------------------- #
# Committed-dataset shape checks (no laya; uses the real JSONL)
# --------------------------------------------------------------------------- #
def test_committed_jsonl_parses_and_matches_csv_reference(tmp_path):
    from advisor import DATA_DIR

    jsonl = DATA_DIR / "decisions_v2.jsonl"
    csv = DATA_DIR / "decisions_v2.csv"
    if not jsonl.exists() or not csv.exists():
        pytest.skip("v2 dataset not present")

    import pandas as pd

    rows = load_jsonl_rows(jsonl)
    df = pd.read_csv(csv)
    assert len(rows) == len(df)

    # JSONL and CSV are in the same row order; the JSONL reference action
    # (expected or argmax gold) must equal the CSV's reference_action.
    for i in range(0, len(rows), 97):  # sample, not all 864, to keep it quick
        assert reference_action(rows[i]) == df.iloc[i]["reference_action"]
        legal = row_legal_actions(rows[i])
        # legal set must match the row's index_exists
        if bool(df.iloc[i]["index_exists"]):
            assert set(legal) == {"KEEP", "DROP"}
        else:
            assert set(legal) == {"CREATE", "NO-OP"}


# --------------------------------------------------------------------------- #
# Model tests (guarded — skip when laya is absent)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not HAS_LAYA, reason="laya not installed")
def test_laya_advisor_predicts_one_row():
    from advisor import DATA_DIR
    from advisor.laya_model import LayaAdvisor

    jsonl = DATA_DIR / "decisions_v2.jsonl"
    if not jsonl.exists():
        pytest.skip("v2 dataset not present")
    rows = load_jsonl_rows(jsonl)
    advisor = LayaAdvisor.load()
    pred = advisor.predict_row(rows[0])
    assert pred.action in set(ACTIONS)
    assert pred.proba.shape == (len(ACTIONS),)
    assert pred.proba.sum() == pytest.approx(1.0, abs=1e-6)
    # only legal actions carry mass
    legal = set(row_legal_actions(rows[0]))
    idx = {a: i for i, a in enumerate(ACTIONS)}
    for a in ACTIONS:
        if a not in legal:
            assert pred.proba[idx[a]] == 0.0

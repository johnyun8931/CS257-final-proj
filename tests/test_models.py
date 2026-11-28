"""Week 4 — classical models + metrics. DB-independent.

Covers the decisions the HANDOFF asked to be made explicit:
    * features = the decision-state fields, identifiers excluded;
    * legal-action masking (absent -> {CREATE,NO-OP}, present -> {KEEP,DROP});
    * sample_weight is honored by fit;
    * the committed split is by workload mix (not random);
    * metrics behave (macro-F1, calibration edge cases).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from advisor import DATA_DIR
from advisor.candidates import ABSENT_ACTIONS, CREATE, DROP, KEEP, NO_OP, PRESENT_ACTIONS
from advisor.metrics import (
    brier_score,
    evaluate,
    expected_calibration_error,
    macro_f1,
)
from advisor.models import (
    ACTIONS,
    FEATURE_COLUMNS,
    apply_mask,
    decode_labels,
    encode_labels,
    legal_mask,
    load_dataset,
    make_random_forest,
    make_xgboost,
    split_frames,
    to_dataset,
)
from advisor.state import FEATURE_FIELDS

CSV = DATA_DIR / "decisions_v2.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="v2 dataset not present")


@pytest.fixture(scope="module")
def df():
    return load_dataset(CSV)


# ------------------------------- features ------------------------------------
def test_features_are_the_decision_state_fields():
    # No drift: the model consumes exactly the shared decision-state features.
    assert tuple(FEATURE_COLUMNS) == tuple(FEATURE_FIELDS)


def test_identifiers_are_not_features():
    for ident in ("scenario_id", "table", "column", "archetype", "start_state", "mix"):
        assert ident not in FEATURE_COLUMNS


def test_to_dataset_shapes(df):
    data = to_dataset(df)
    assert data.X.shape == (len(df), len(FEATURE_COLUMNS))
    assert data.y.shape == (len(df),)
    assert data.weight.shape == (len(df),)
    # index_exists encoded as 0/1 int in the matrix.
    assert set(np.unique(data.X["index_exists"])) <= {0, 1}


# ------------------------------ label coding ---------------------------------
def test_label_roundtrip():
    s = pd.Series([CREATE, NO_OP, KEEP, DROP])
    assert list(decode_labels(encode_labels(s))) == [CREATE, NO_OP, KEEP, DROP]


# ------------------------------- split ---------------------------------------
def test_split_is_by_mix(df):
    train, test = split_frames(df)
    # train is the baseline mix, test is the shifted mix; disjoint, non-empty.
    assert len(train) > 0 and len(test) > 0
    assert set(train["mix"].unique()) == {"baseline"}
    assert set(test["mix"].unique()) == {"shifted"}
    assert len(train) + len(test) == len(df)


# ------------------------------- masking -------------------------------------
def test_legal_mask_absent_and_present():
    mask = legal_mask(np.array([False, True]))
    absent_actions = {a for a, keep in zip(ACTIONS, mask[0], strict=False) if keep}
    present_actions = {a for a, keep in zip(ACTIONS, mask[1], strict=False) if keep}
    assert absent_actions == set(ABSENT_ACTIONS)
    assert present_actions == set(PRESENT_ACTIONS)


def test_apply_mask_zeros_illegal_and_renormalizes():
    # One absent row, one present row; uniform raw probabilities.
    proba = np.full((2, 4), 0.25)
    masked = apply_mask(proba, np.array([False, True]))
    # Rows sum to 1 and illegal columns are exactly zero.
    assert np.allclose(masked.sum(axis=1), 1.0)
    create_i, noop_i = ACTIONS.index(CREATE), ACTIONS.index(NO_OP)
    keep_i, drop_i = ACTIONS.index(KEEP), ACTIONS.index(DROP)
    assert masked[0, keep_i] == 0.0 and masked[0, drop_i] == 0.0
    assert masked[1, create_i] == 0.0 and masked[1, noop_i] == 0.0


def test_apply_mask_all_illegal_falls_back_to_legal_uniform():
    # All probability mass on illegal actions for an absent row -> legal uniform.
    proba = np.zeros((1, 4))
    proba[0, ACTIONS.index(KEEP)] = 1.0  # illegal when absent
    masked = apply_mask(proba, np.array([False]))
    assert np.isclose(masked[0, ACTIONS.index(CREATE)], 0.5)
    assert np.isclose(masked[0, ACTIONS.index(NO_OP)], 0.5)
    assert masked[0, ACTIONS.index(KEEP)] == 0.0


# ------------------------- training + legality -------------------------------
@pytest.mark.parametrize("factory", [make_random_forest, make_xgboost])
def test_predictions_are_always_legal(df, factory):
    train, test = split_frames(df)
    data = to_dataset(train)
    test_data = to_dataset(test)
    model = factory(seed=0).fit(data)
    preds = model.predict(test_data.X, test_data.index_exists)
    for action, exists in zip(preds, test_data.index_exists, strict=False):
        if exists:
            assert action in PRESENT_ACTIONS
        else:
            assert action in ABSENT_ACTIONS


@pytest.mark.parametrize("factory", [make_random_forest, make_xgboost])
def test_predict_proba_aligned_and_normalized(df, factory):
    train, _ = split_frames(df)
    data = to_dataset(train)
    model = factory(seed=0).fit(data)
    proba = model.predict_proba(data.X)
    assert proba.shape == (len(data), len(ACTIONS))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_sample_weight_changes_the_fit(df):
    # Zeroing all but a handful of weights must change what the model learns.
    train, _ = split_frames(df)
    data = to_dataset(train)
    full = make_random_forest(seed=0).fit(data)

    skewed = to_dataset(train)
    w = np.zeros_like(skewed.weight)
    w[:10] = 1.0
    skewed = type(skewed)(X=skewed.X, y=skewed.y, weight=w, index_exists=skewed.index_exists)
    reduced = make_random_forest(seed=0).fit(skewed)

    p_full = full.predict_proba(data.X)
    p_reduced = reduced.predict_proba(data.X)
    assert not np.allclose(p_full, p_reduced)


def test_fit_then_predict_beats_trivial_on_train(df):
    # Sanity: a fitted model reproduces the train labels better than chance.
    train, _ = split_frames(df)
    data = to_dataset(train)
    model = make_random_forest(seed=0).fit(data)
    preds = model.predict(data.X, data.index_exists)
    acc = (preds == decode_labels(data.y)).mean()
    assert acc > 0.5


# -------------------------------- metrics ------------------------------------
def test_macro_f1_perfect_and_zero():
    y = np.array([CREATE, NO_OP, KEEP, DROP])
    assert macro_f1(y, y) == pytest.approx(1.0)
    wrong = np.array([NO_OP, CREATE, DROP, KEEP])
    assert macro_f1(y, wrong) == pytest.approx(0.0)


def test_brier_bounds():
    y = np.array([CREATE, DROP])
    # Perfect confident probabilities -> Brier 0.
    perfect = np.zeros((2, 4))
    perfect[0, ACTIONS.index(CREATE)] = 1.0
    perfect[1, ACTIONS.index(DROP)] = 1.0
    assert brier_score(y, perfect) == pytest.approx(0.0)
    # Confidently wrong -> Brier 2 per row.
    wrong = np.zeros((2, 4))
    wrong[0, ACTIONS.index(DROP)] = 1.0
    wrong[1, ACTIONS.index(CREATE)] = 1.0
    assert brier_score(y, wrong) == pytest.approx(2.0)


def test_ece_perfect_calibration_is_zero():
    # Always-correct predictions with full confidence are perfectly calibrated.
    y = np.array([CREATE, DROP, KEEP, NO_OP])
    conf = np.ones(4)
    assert expected_calibration_error(y, y, conf) == pytest.approx(0.0)


def test_evaluate_without_proba_reports_nan_calibration():
    # All four actions present so macro-F1 averages over the full action set.
    y = np.array([CREATE, NO_OP, KEEP, DROP])
    ev = evaluate("x", y, y, proba=None)
    assert np.isnan(ev.brier) and np.isnan(ev.ece)
    assert ev.macro_f1 == pytest.approx(1.0)
    assert ev.confusion.shape == (len(ACTIONS), len(ACTIONS))


def test_macro_f1_averages_over_all_four_actions():
    # Spec: macro-F1 is "across the four actions". Perfect prediction on a
    # 2-of-4-action set therefore scores 0.5 (two absent classes contribute 0),
    # which is the intended behavior, not a bug.
    y = np.array([KEEP, DROP])
    assert macro_f1(y, y) == pytest.approx(0.5)

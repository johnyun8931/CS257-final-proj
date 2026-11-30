"""Week 6 — gather each method's index recommendations on the held-out mix.

DB-free: every method decides from the committed feature CSV
(``data/decisions_v2.csv``, ``split==test``), exactly the inputs it saw in
Weeks 4-5. No measurement happens here; this only produces, per method, one
``Recommendation`` (action) per held-out candidate. The measured *cost* of
those actions is scored separately in :mod:`advisor.outcomes` against the cached
state costs.

Methods:
    * ``no_index``   — NoIndexAdvisor (reference bar).
    * ``rule_based`` — RuleBasedAdvisor (reference bar).
    * ``random_forest`` / ``xgboost`` — trained on ``split==train`` as in Week 4,
      predicted (legal-masked) on the held-out rows.
    * ``laya_finetuned`` — OPTIONAL: read per-row predictions from a CSV if one
      is supplied (Week 5 did not commit them; re-running Laya needs a GPU).
      Absent -> the method is simply skipped, with a note.
"""

from __future__ import annotations

import pandas as pd

from .baselines import NoIndexAdvisor, RuleBasedAdvisor
from .features import CandidateFeatures
from .models import (
    apply_mask,
    decode_labels,
    make_random_forest,
    make_xgboost,
    split_frames,
    to_dataset,
)
from .outcomes import Recommendation

# Methods that are always runnable here (no GPU / no extra files).
BASELINE_METHODS = ("no_index", "rule_based")
MODEL_METHODS = ("random_forest", "xgboost")


def features_from_row(row) -> CandidateFeatures:
    """Reconstruct a CandidateFeatures from a CSV row (baselines consume these).

    Mirrors ``scripts/train_classical.py::_features_from_row`` so the baselines
    see exactly the features they were tested on in Week 4.
    """
    return CandidateFeatures(
        table=str(row["table"]),
        column=str(row["column"]),
        query_frequency=float(row["query_frequency"]),
        est_selectivity=float(row["est_selectivity"]),
        est_cardinality=float(row["est_cardinality"]),
        explain_startup_cost=float(row["explain_startup_cost"]),
        explain_total_cost=float(row["explain_total_cost"]),
        explain_plan_rows=float(row["explain_plan_rows"]),
        index_exists=bool(row["index_exists"]),
        index_scans_observed=int(row["index_scans_observed"]),
        index_size_bytes=int(row["index_size_bytes"]),
        workload_write_rate=float(row["workload_write_rate"]),
        column_write_rate=float(row["column_write_rate"]),
    )


def _recs_from_actions(test_df: pd.DataFrame, actions) -> list[Recommendation]:
    return [
        Recommendation(str(r["scenario_id"]), str(r["table"]), str(r["column"]), str(a))
        for (_, r), a in zip(test_df.iterrows(), actions, strict=True)
    ]


def baseline_recommendations(method: str, test_df: pd.DataFrame) -> list[Recommendation]:
    advisor = NoIndexAdvisor() if method == "no_index" else RuleBasedAdvisor()
    actions = [advisor.decide(features_from_row(r)).action for _, r in test_df.iterrows()]
    return _recs_from_actions(test_df, actions)


def model_recommendations(
    method: str, df: pd.DataFrame, test_df: pd.DataFrame, *, seed: int = 0
) -> list[Recommendation]:
    """Train the model on split==train (Week-4 recipe), predict on held-out rows."""
    train_df, _ = split_frames(df)
    train = to_dataset(train_df)
    test = to_dataset(test_df)
    factory = make_random_forest if method == "random_forest" else make_xgboost
    model = factory(seed=seed).fit(train)
    proba = apply_mask(model.predict_proba(test.X), test.index_exists)
    actions = decode_labels(proba.argmax(axis=1))
    return _recs_from_actions(test_df, actions)


def laya_recommendations(test_df: pd.DataFrame, preds_df: pd.DataFrame) -> list[Recommendation]:
    """Build Laya recommendations from a committed per-row predictions CSV.

    ``preds_df`` must carry ``scenario_id, table, column, predicted_action``.
    Joined to the held-out rows so order/coverage are validated.
    """
    key = ["scenario_id", "table", "column"]
    merged = test_df[key].merge(preds_df, on=key, how="left", validate="one_to_one")
    missing = merged["predicted_action"].isna().sum()
    if missing:
        raise ValueError(f"Laya predictions missing for {missing} held-out candidates")
    return [
        Recommendation(str(r["scenario_id"]), str(r["table"]), str(r["column"]),
                       str(r["predicted_action"]))
        for _, r in merged.iterrows()
    ]


def all_recommendations(
    df: pd.DataFrame,
    *,
    seed: int = 0,
    laya_preds: pd.DataFrame | None = None,
) -> dict[str, list[Recommendation]]:
    """Every runnable method's recommendations on the held-out (split==test) set.

    ``laya_finetuned`` is included only if ``laya_preds`` is provided.
    """
    _, test_df = split_frames(df)
    out: dict[str, list[Recommendation]] = {}
    for m in BASELINE_METHODS:
        out[m] = baseline_recommendations(m, test_df)
    for m in MODEL_METHODS:
        out[m] = model_recommendations(m, df, test_df, seed=seed)
    if laya_preds is not None:
        out["laya_finetuned"] = laya_recommendations(test_df, laya_preds)
    return out

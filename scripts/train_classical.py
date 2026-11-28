"""Week 4 — train the classical learned advisors and compare them to baselines.

Turns the committed v2 dataset into the first real *results*: an accuracy
comparison, on the workload-mix holdout, of

    * the non-learned baselines (no-index, rule-based) — the bar to beat,
    * Random Forest,
    * XGBoost,

against the reference action under the declared cost objective
(``docs/experiment-spec.md``). CPU-only; reads ``data/decisions_v2.csv`` and
needs no database.

What it reports (success criteria from the experiment spec):
    * macro-F1 (primary), per-action precision/recall,
    * probability calibration (multiclass Brier + ECE) for methods that emit
      probabilities,
    * variance, not just a point estimate: stratified CV on the train mix, and
      the held-out test score averaged over several seeds.

Decisions (also documented in ``src/advisor/models.py``):
    * train on ``split==train`` (baseline mix), test on ``split==test``
      (shifted mix) — the holdout is by workload mix, never a random split;
    * features = the 11 decision-state fields; identifiers and the archetype /
      start_state construction knobs are excluded (see models.py);
    * ``sample_weight`` = per-row confidence is passed into ``.fit``;
    * predictions are masked to the legal action set for the row's index state.

Usage:
    python scripts/train_classical.py
    python scripts/train_classical.py --seeds 0 1 2 3 4 --cv-folds 5
    python scripts/train_classical.py --json docs/week4-results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

# Make src/ importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor import DATA_DIR  # noqa: E402
from advisor.baselines import NoIndexAdvisor, RuleBasedAdvisor  # noqa: E402
from advisor.features import CandidateFeatures  # noqa: E402
from advisor.metrics import Evaluation, evaluate, macro_f1  # noqa: E402
from advisor.models import (  # noqa: E402
    ACTIONS,
    FEATURE_COLUMNS,
    MODEL_FACTORIES,
    apply_mask,
    decode_labels,
    load_dataset,
    split_frames,
    to_dataset,
)

DEFAULT_CSV = DATA_DIR / "decisions_v2.csv"


# --------------------------------------------------------------------------- #
# Baselines on v2 (the bar to beat) — no training needed
# --------------------------------------------------------------------------- #
def _features_from_row(row) -> CandidateFeatures:
    """Reconstruct a CandidateFeatures from a CSV row so baselines can score v2."""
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


def baseline_predictions(advisor, df) -> np.ndarray:
    rows = [_features_from_row(r) for _, r in df.iterrows()]
    return np.array([advisor.decide(f).action for f in rows], dtype=object)


def evaluate_baselines(test_df) -> list[Evaluation]:
    """Agreement of the non-learned baselines with the reference action on test."""
    y_true = test_df["reference_action"].to_numpy(dtype=object)
    results = []
    for advisor in (NoIndexAdvisor(), RuleBasedAdvisor()):
        y_pred = baseline_predictions(advisor, test_df)
        results.append(evaluate(advisor.name, y_true, y_pred, proba=None))
    return results


# --------------------------------------------------------------------------- #
# Cross-validation on the train mix (variance of the estimate)
# --------------------------------------------------------------------------- #
def cross_validate(factory, train_df, *, folds: int, seed: int) -> list[float]:
    """Stratified-k-fold macro-F1 on the train split (with legality masking)."""
    data = to_dataset(train_df)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = []
    X = data.X.reset_index(drop=True)
    for tr_idx, va_idx in skf.split(X, data.y):
        model = factory(seed=seed)
        fold_train = _subset(data, tr_idx)
        model.fit(fold_train)
        y_pred = model.predict(X.iloc[va_idx], data.index_exists[va_idx])
        y_true = decode_labels(data.y[va_idx])
        scores.append(macro_f1(y_true, y_pred))
    return scores


def _subset(data, idx):
    from advisor.models import Dataset

    return Dataset(
        X=data.X.iloc[idx].reset_index(drop=True),
        y=data.y[idx],
        weight=data.weight[idx],
        index_exists=data.index_exists[idx],
    )


# --------------------------------------------------------------------------- #
# Held-out evaluation over seeds (variance of the headline number)
# --------------------------------------------------------------------------- #
def evaluate_model_over_seeds(
    name, factory, train_df, test_df, seeds
) -> tuple[Evaluation, dict]:
    """Train on train mix, evaluate on the held-out test mix, for each seed.

    Returns the evaluation from the first seed (for the per-action / calibration
    detail) plus a dict of macro-F1 mean/std across seeds.
    """
    train = to_dataset(train_df)
    test = to_dataset(test_df)
    y_true = decode_labels(test.y)

    macro_scores = []
    first_eval = None
    for seed in seeds:
        model = factory(seed=seed)
        model.fit(train)
        proba = apply_mask(model.predict_proba(test.X), test.index_exists)
        y_pred = decode_labels(proba.argmax(axis=1))
        ev = evaluate(name, y_true, y_pred, proba=proba)
        macro_scores.append(ev.macro_f1)
        if first_eval is None:
            first_eval = ev
    variance = {
        "seeds": list(seeds),
        "macro_f1_mean": float(np.mean(macro_scores)),
        "macro_f1_std": float(np.std(macro_scores)),
        "macro_f1_per_seed": [float(s) for s in macro_scores],
    }
    return first_eval, variance


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _eval_to_dict(ev: Evaluation) -> dict:
    return {
        "method": ev.method,
        "macro_f1": ev.macro_f1,
        "accuracy": ev.accuracy,
        "brier": ev.brier,
        "ece": ev.ece,
        "per_action": [
            {
                "action": pa.action,
                "precision": pa.precision,
                "recall": pa.recall,
                "f1": pa.f1,
                "support": pa.support,
            }
            for pa in ev.per_action
        ],
        "confusion": {
            "labels": list(ACTIONS),
            "matrix": ev.confusion.tolist(),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Week 4 classical model training.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--json", type=Path, default=None, help="write results JSON here")
    args = parser.parse_args(argv)

    if not args.csv.exists():
        print(f"ERROR: dataset not found: {args.csv}", file=sys.stderr)
        return 2

    df = load_dataset(args.csv)
    train_df, test_df = split_frames(df)
    print(
        f"Dataset {args.csv.name}: {len(df)} rows "
        f"(train/baseline-mix={len(train_df)}, test/shifted-mix={len(test_df)})"
    )
    print(f"Features ({len(FEATURE_COLUMNS)}): {', '.join(FEATURE_COLUMNS)}")
    print("Holdout: by workload mix (train=baseline, test=shifted). "
          "Weighting: sample_weight = per-row confidence.\n")

    results: dict[str, object] = {
        "dataset": args.csv.name,
        "n_rows": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "features": list(FEATURE_COLUMNS),
        "seeds": list(args.seeds),
        "cv_folds": args.cv_folds,
        "baselines": {},
        "models": {},
    }

    # 1. Baselines on the held-out test mix (the bar to beat).
    print("=" * 70)
    print("BASELINES on held-out test mix (agreement with reference action)")
    print("=" * 70)
    baseline_f1 = {}
    for ev in evaluate_baselines(test_df):
        print(ev.summary())
        results["baselines"][ev.method] = _eval_to_dict(ev)
        baseline_f1[ev.method] = ev.macro_f1
    bar = max(baseline_f1.values())
    print(f"\nBar to beat (best baseline macro-F1): {bar:.3f}\n")

    # 2+3. Learned models: CV variance on train, held-out score over seeds.
    print("=" * 70)
    print("LEARNED MODELS")
    print("=" * 70)
    for name, factory in MODEL_FACTORIES.items():
        cv_scores = cross_validate(factory, train_df, folds=args.cv_folds, seed=args.seeds[0])
        test_eval, variance = evaluate_model_over_seeds(
            name, factory, train_df, test_df, args.seeds
        )
        print(f"\n[{name}]")
        print(
            f"  train CV macro-F1 ({args.cv_folds}-fold): "
            f"{np.mean(cv_scores):.3f} +/- {np.std(cv_scores):.3f}"
        )
        print(
            f"  held-out test macro-F1 over {len(args.seeds)} seeds: "
            f"{variance['macro_f1_mean']:.3f} +/- {variance['macro_f1_std']:.3f}"
        )
        verdict = "BEATS" if variance["macro_f1_mean"] >= bar else "below"
        print(f"  vs best baseline ({bar:.3f}): {verdict}")
        print("  held-out detail (seed %d):" % args.seeds[0])
        print("\n".join("  " + line for line in test_eval.summary().splitlines()))
        entry = _eval_to_dict(test_eval)
        entry["cv_macro_f1_mean"] = float(np.mean(cv_scores))
        entry["cv_macro_f1_std"] = float(np.std(cv_scores))
        entry["cv_macro_f1_per_fold"] = [float(s) for s in cv_scores]
        entry["holdout_variance"] = variance
        results["models"][name] = entry

    # Summary table.
    print("\n" + "=" * 70)
    print("SUMMARY — macro-F1 on held-out shifted mix")
    print("=" * 70)
    for method, f1 in baseline_f1.items():
        print(f"  {method:<16} {f1:.3f}   (baseline)")
    for name in MODEL_FACTORIES:
        v = results["models"][name]["holdout_variance"]
        print(f"  {name:<16} {v['macro_f1_mean']:.3f} +/- {v['macro_f1_std']:.3f}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nResults written to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

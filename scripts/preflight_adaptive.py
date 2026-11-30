"""Pre-flight for Week 6.1 (adaptive loop): can the Week-4 models decide from
features that are OBSERVABLE BEFORE an index exists?

In a live loop, when a candidate index is ABSENT the model must choose
CREATE vs NO-OP from features it can see without the index. Two features are
*only* non-zero once the index exists:
    - index_scans_observed  (usage stat; 0 while absent)
    - index_size_bytes      (catalog size; 0 while absent)

If the models rely on those to make the CREATE/NO-OP call, the live loop (which
starts absent) is feeding them out-of-distribution zeros and their decisions
won't match the offline numbers. This script checks that two ways:

  1. Feature importances, grouped by observability.
  2. An ablation: zero the two post-index features on ABSENT rows (the live-loop
     condition) and measure the held-out accuracy drop on those rows.

No DB needed; reads the committed CSV.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor import DATA_DIR  # noqa: E402
from advisor.models import (  # noqa: E402
    FEATURE_COLUMNS,
    decode_labels,
    load_dataset,
    make_random_forest,
    make_xgboost,
    split_frames,
    to_dataset,
)

POST_INDEX_ONLY = ("index_scans_observed", "index_size_bytes")
PRE_INDEX = tuple(f for f in FEATURE_COLUMNS if f not in POST_INDEX_ONLY)


def _importances(model) -> dict[str, float]:
    est = model.estimator
    imp = getattr(est, "feature_importances_", None)
    if imp is None:
        return {}
    return dict(zip(FEATURE_COLUMNS, (float(x) for x in imp), strict=True))


def _absent_mask(df) -> np.ndarray:
    return (~df["index_exists"].astype(bool)).to_numpy()


def main() -> int:
    df = load_dataset(DATA_DIR / "decisions_v2.csv")
    train_df, test_df = split_frames(df)
    train = to_dataset(train_df)
    test = to_dataset(test_df)
    y_true = decode_labels(test.y)

    test_absent = _absent_mask(test_df)
    print(f"held-out rows: {len(test_df)}  (absent={int(test_absent.sum())}, "
          f"present={int((~test_absent).sum())})")
    print(f"post-index-only features: {POST_INDEX_ONLY}\n")

    for name, factory in (("random_forest", make_random_forest), ("xgboost", make_xgboost)):
        model = factory(seed=0).fit(train)

        # 1. importances by observability
        imp = _importances(model)
        pre = sum(imp[f] for f in PRE_INDEX)
        post = sum(imp[f] for f in POST_INDEX_ONLY)
        print(f"[{name}] feature importances")
        for f in sorted(imp, key=imp.get, reverse=True):
            tag = "POST-INDEX" if f in POST_INDEX_ONLY else ""
            print(f"    {f:<22} {imp[f]:.3f}  {tag}")
        print(f"    -> pre-index total  {pre:.3f}")
        print(f"    -> post-index total {post:.3f}")

        # 2. ablation on ABSENT rows: zero the post-index features (live-loop cond.)
        X_abl = test.X.copy()
        for f in POST_INDEX_ONLY:
            col = X_abl[f].to_numpy().copy()
            col[test_absent] = 0.0            # already 0 for absent in data; explicit
            X_abl[f] = col
        # present rows: also zero to see the worst case for the loop's present->keep/drop
        X_abl_present = test.X.copy()
        for f in POST_INDEX_ONLY:
            X_abl_present[f] = 0.0

        base_pred = model.predict(test.X, test.index_exists)
        base_acc_absent = (base_pred[test_absent] == y_true[test_absent]).mean()
        base_acc_present = (base_pred[~test_absent] == y_true[~test_absent]).mean()

        # absent-row accuracy is unaffected by zeroing (already zero there), but
        # verify; the real risk is present rows if the loop ever lacks fresh stats.
        abl_pred = model.predict(X_abl, test.index_exists)
        abl_acc_absent = (abl_pred[test_absent] == y_true[test_absent]).mean()

        abl_pred_p = model.predict(X_abl_present, test.index_exists)
        abl_acc_present = (abl_pred_p[~test_absent] == y_true[~test_absent]).mean()

        print(f"    absent-row acc:  base {base_acc_absent:.3f}  "
              f"(post-index already 0 here, sanity {abl_acc_absent:.3f})")
        print(f"    present-row acc: base {base_acc_present:.3f}  "
              f"-> if post-index zeroed {abl_acc_present:.3f}  "
              f"(drop {base_acc_present - abl_acc_present:+.3f})\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

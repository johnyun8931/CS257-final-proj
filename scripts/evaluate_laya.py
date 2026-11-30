"""Week 5 — evaluate base (zero-shot) Laya on the held-out shifted mix.

The headline Week-5 number: un-fine-tuned Laya's macro-F1 / per-action
precision-recall / calibration (Brier + ECE) on the SAME ``split==test``
(shifted mix) rows the Week-4 trees were tested on, scored with the SAME
``advisor.metrics.evaluate`` so the comparison is apples-to-apples.

Reads ``data/decisions_v2.jsonl`` (the committed Laya view), filters to the
test split, runs ``LayaAdvisor`` over those rows, and writes
``docs/week5-results.json`` in the Week-4 JSON structure (merging the Week-4
rows so the side-by-side table lives in one file). A single zero-shot pass has
no seed variance — it is reported as a point estimate, and the script says so.

Usage:
    python scripts/evaluate_laya.py                 # full zero-shot eval (GPU)
    python scripts/evaluate_laya.py --limit 8       # CPU sanity on a tiny slice
    python scripts/evaluate_laya.py --device cuda
    python scripts/evaluate_laya.py --method laya_finetuned --model-id <path>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Make src/ importable when run as a plain script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor import DATA_DIR, DOCS_DIR  # noqa: E402
from advisor.laya_model import (  # noqa: E402
    LayaAdvisor,
    load_jsonl_rows,
    reference_action,
)
from advisor.metrics import Evaluation, evaluate  # noqa: E402
from advisor.models import ACTIONS  # noqa: E402

DEFAULT_JSONL = DATA_DIR / "decisions_v2.jsonl"
DEFAULT_RESULTS = DOCS_DIR / "week5-results.json"
WEEK4_RESULTS = DOCS_DIR / "week4-results.json"


def _eval_to_dict(ev: Evaluation) -> dict:
    """Same serialization as scripts/train_classical.py so the files line up."""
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
        "confusion": {"labels": list(ACTIONS), "matrix": ev.confusion.tolist()},
    }


def _week4_bar() -> dict[str, float]:
    """Read the Week-4 macro-F1 numbers for a side-by-side table, if present."""
    if not WEEK4_RESULTS.exists():
        return {}
    data = json.loads(WEEK4_RESULTS.read_text(encoding="utf-8"))
    bar: dict[str, float] = {}
    for method, entry in data.get("baselines", {}).items():
        bar[method] = float(entry["macro_f1"])
    for method, entry in data.get("models", {}).items():
        hv = entry.get("holdout_variance")
        bar[method] = float(hv["macro_f1_mean"]) if hv else float(entry["macro_f1"])
    return bar


def evaluate_laya(
    rows: list[dict],
    *,
    method: str,
    model_id: str | None,
    device: str | None,
    token: str | None,
) -> tuple[Evaluation, dict]:
    """Run Laya over the given rows and score with the shared metric bundle."""
    y_true = np.array([reference_action(r) for r in rows], dtype=object)

    advisor = LayaAdvisor.load(model_id, device=device, token=token)
    y_pred, proba = advisor.predict_both(rows)

    ev = evaluate(method, y_true, y_pred, proba=proba)
    meta = {
        "laya_version": advisor.laya_version,
        "model_id": advisor.model_id,
        "revision": advisor.revision,
        "device": device or "auto",
        "n_rows": len(rows),
        "point_estimate": True,  # single zero-shot pass; no seed variance
    }
    return ev, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Week 5 Laya evaluation.")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--json", type=Path, default=DEFAULT_RESULTS, help="results JSON out")
    parser.add_argument("--split", default="test", help="which split to evaluate (default: test)")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N rows")
    parser.add_argument("--device", default=None, help="torch device, e.g. cuda / cpu")
    parser.add_argument(
        "--model-id", default=None, help="override model id / local checkpoint path"
    )
    parser.add_argument("--method", default="laya_zeroshot", help="method name in the results JSON")
    parser.add_argument("--token", default=None, help="HF token (else read HF_TOKEN env)")
    args = parser.parse_args(argv)

    if not args.jsonl.exists():
        print(f"ERROR: dataset not found: {args.jsonl}", file=sys.stderr)
        return 2

    rows = [r for r in load_jsonl_rows(args.jsonl) if r.get("split") == args.split]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        print(f"ERROR: no rows for split={args.split!r}", file=sys.stderr)
        return 2

    print(
        f"Evaluating Laya on split={args.split!r}: {len(rows)} rows "
        f"({'held-out shifted mix' if args.split == 'test' else args.split})"
    )
    if args.limit is not None:
        print(f"  (--limit {args.limit}: sanity slice, NOT the headline number)")

    ev, meta = evaluate_laya(
        rows,
        method=args.method,
        model_id=args.model_id,
        device=args.device,
        token=args.token,
    )

    print(f"\nLoaded: {meta['model_id']} (laya {meta['laya_version']}, rev {meta['revision']})")
    print("Zero-shot = single pass, point estimate (no seed variance).\n")
    print(ev.summary())
    print("\nConfusion (rows=true, cols=pred), labels:", list(ACTIONS))
    print(ev.confusion)

    # Side-by-side with the Week-4 bar.
    bar = _week4_bar()
    print("\n" + "=" * 70)
    print("SUMMARY - macro-F1 on held-out shifted mix")
    print("=" * 70)
    order = ["no_index", "rule_based", "random_forest", "xgboost"]
    for m in order:
        if m in bar:
            tag = "(baseline)" if m in ("no_index", "rule_based") else ""
            print(f"  {m:<16} {bar[m]:.3f}   {tag}")
    print(f"  {args.method:<16} {ev.macro_f1:.3f}   (this run)")
    best_classical = max(
        (v for k, v in bar.items() if k in ("random_forest", "xgboost")), default=None
    )
    if best_classical is not None:
        gap = ev.macro_f1 - best_classical
        verdict = "competitive with" if gap >= -0.03 else "below"
        print(
            f"\n  vs best classical ({best_classical:.3f}): Laya is {verdict} "
            f"(delta macro-F1 = {gap:+.3f})"
        )

    # Write / merge results JSON (keep any previously-written Laya rows).
    results: dict = {}
    if args.json.exists():
        try:
            results = json.loads(args.json.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            results = {}
    results.setdefault("dataset", args.jsonl.name)
    results.setdefault("split", args.split)
    results.setdefault("week4_macro_f1", bar)
    results.setdefault("methods", {})
    entry = _eval_to_dict(ev)
    entry["meta"] = meta
    results["methods"][args.method] = entry

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nResults written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

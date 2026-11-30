"""Week 5 Task 3 — fine-tune Laya on the train split (GPU).

Zero-shot Laya collapses to one action per state (NO-OP when absent, KEEP when
present) and scores macro-F1 ~0.34, far below the Week-4 trees. This script
fine-tunes the typed-decision checkpoint on the dataset's **train** split only
(the ``baseline`` mix; the ``shifted`` test mix is never touched, same holdout
discipline as Week 4) so the model learns the declared cost objective's
reference policy, then leaves the result to ``evaluate_laya.py`` to score on the
held-out mix.

Uses Laya's own fine-tune entry point, ``laya.train.finetune``, which:
  * reads the ``laya-train`` JSONL directly (``expected`` -> hard target,
    ``gold`` -> soft/teacher target), exactly the labels the dataset emits;
  * holds out a calibration slice *from train* (``calib_frac``) and fits
    per-type temperatures — so calibration is learned on train, not the test mix;
  * trains with the RL-calibrated-decision (``rlcd``) loss and detects prior
    collapse.

We do a full fine-tune (low encoder LR) rather than LoRA: ``TrainConfig`` has no
LoRA flag, the dataset is small, and the native path is the supported one. The
plan always flagged LoRA as "only if useful"; this is the simpler supported
route and is documented as such.

Usage:
    python scripts/finetune_laya.py --device cuda
    python scripts/finetune_laya.py --dry-run           # validate data + budget only
    python scripts/finetune_laya.py --epochs 6 --out models/laya-indexadvisor
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from advisor import DATA_DIR, REPO_ROOT  # noqa: E402
from advisor.laya_model import QUESTION_NAME, load_jsonl_rows  # noqa: E402

DEFAULT_JSONL = DATA_DIR / "decisions_v2.jsonl"
DEFAULT_OUT = REPO_ROOT / "models" / "laya-indexadvisor"


def to_train_row(row: dict) -> dict:
    """Reshape a committed JSONL row into the shape ``laya.train`` expects.

    The committed dataset (``advisor.state``) stores ``questions`` / ``gold`` /
    ``expected`` as position-aligned **lists**; ``laya.train.items_from_rows``
    indexes them as **dicts** keyed by question id. We re-key all three under a
    single id (``"action"``, the same key the eval adapter uses) so the one
    choice question lines up with its target. The committed file is never
    modified — this rewrites a temp copy only.
    """
    questions = row["questions"]
    out: dict = {"state": row["state"], "questions": {QUESTION_NAME: questions[0]}}
    gold = row.get("gold")
    if gold:
        # Committed gold is the bare distribution {action: prob}; laya.train's
        # target_from_gold reads gold_q["probabilities"], so wrap it.
        out["gold"] = {QUESTION_NAME: {"probabilities": gold[0]}}
    expected = row.get("expected")
    if expected is not None:
        val = expected[0] if isinstance(expected, list) else expected
        out["expected"] = {QUESTION_NAME: val}
    return out


def write_train_split(jsonl_path: Path, out_path: Path) -> int:
    """Write only ``split==train`` rows (reshaped) to ``out_path``; return count.

    Holdout discipline: fine-tuning must never see the ``shifted`` test mix.
    """
    rows = [r for r in load_jsonl_rows(jsonl_path) if r.get("split") == "train"]
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(to_train_row(r)) + "\n")
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Week 5 Laya fine-tune (train split only).")
    parser.add_argument("--jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output checkpoint dir")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--grad-checkpointing",
        action="store_true",
        default=True,
        help="trade compute for memory (on by default for 8GB cards)",
    )
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="train only the decision head (lowest memory; fastest)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="validate data + budget, no training"
    )
    parser.add_argument("--token", default=None, help="HF token (else HF_TOKEN env)")
    args = parser.parse_args(argv)

    if not args.jsonl.exists():
        print(f"ERROR: dataset not found: {args.jsonl}", file=sys.stderr)
        return 2

    import laya  # noqa: PLC0415  (lazy — heavy dep)
    from laya.train import TrainConfig, dry_run, finetune, resolve_checkpoint_dir

    # Resolve the published typed-decision checkpoint to a local dir.
    model_id, subfolder = laya.DEFAULT_MODELS["typed-decisions"]
    # resolve_checkpoint_dir handles the model id (subfolder is part of the repo
    # layout the loader knows); pass the id, let laya resolve weights.
    base_dir = resolve_checkpoint_dir(model_id, token=args.token)
    print(f"Base checkpoint: {model_id} -> {base_dir}")

    # Materialize the train-only JSONL in a temp file.
    tmp = Path(tempfile.mkdtemp(prefix="laya_train_"))
    train_jsonl = tmp / "train.jsonl"
    n_train = write_train_split(args.jsonl, train_jsonl)
    print(f"Train split: {n_train} rows (baseline mix) -> {train_jsonl}")
    print("Holdout: shifted/test mix is NOT in this file (verified by split filter).")

    cfg = TrainConfig(
        epochs=args.epochs,
        micro_batch=args.micro_batch,
        grad_accum=args.grad_accum,
        seed=args.seed,
        gradient_checkpointing=args.grad_checkpointing,
        freeze_encoder=args.freeze_encoder,
    )

    if args.dry_run:
        report = dry_run(str(train_jsonl), base_dir, config=cfg)
        print("\n=== DRY RUN ===")
        print(json.dumps(report, indent=2, default=str))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"\nFine-tuning {args.epochs} epochs on {args.device} -> {args.out}")
    report = finetune(
        str(train_jsonl),
        base_dir,
        str(args.out),
        config=cfg,
        device=args.device,
    )
    print("\n=== FINE-TUNE REPORT ===")
    print(json.dumps(report, indent=2, default=str))
    print(f"\nCheckpoint written to {args.out}")
    print("Evaluate it with:")
    print(f"  python scripts/evaluate_laya.py --device cuda "
          f"--model-id {args.out} --method laya_finetuned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

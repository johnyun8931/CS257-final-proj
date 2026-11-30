# Week 5 — Laya vs. the Classical Models: Results

**Laya, the Jev-like typed decision model, placed next to the Week-4 classical
bar on the same held-out mix, scored with the same metrics.** This documents
what was built, the real-API decisions, and the measured numbers — zero-shot and
fine-tuned — for Laya against Random Forest, XGBoost, and the baselines, under
the reference action of the declared cost objective (`docs/experiment-spec.md`).

This week covers only the **accuracy** dimension (macro-F1, per-action P/R,
calibration). The real-database-outcome comparison is Week 6.

## Reproduce

```bash
pip install -e .[dev,laya]          # torch/transformers, several GB
# GPU (needed for fine-tune): a Blackwell RTX 50-series needs cu128 torch:
pip install --index-url https://download.pytorch.org/whl/cu128 torch

# zero-shot (headline number, runnable on CPU but slow):
python scripts/evaluate_laya.py --device cuda
# fine-tune on the train split, then re-evaluate on the held-out mix:
python scripts/finetune_laya.py --device cuda --epochs 8 --freeze-encoder \
    --micro-batch 4 --grad-accum 8
python scripts/evaluate_laya.py --device cuda \
    --model-id models/laya-indexadvisor --method laya_finetuned
```

Machine-readable numbers: `docs/week5-results.json`.

## Environment used for these numbers

- **Laya 0.5.7** (`convaiinnovations/laya`, `typed-decisions` subfolder,
  pinned revision `55cf4c4e…`). The `pyproject.toml` extra was bumped from the
  originally-guessed `0.1.0` (which predates the `laya.load(...).predict(...)`
  API) to `0.5.7`.
- **torch 2.11.0+cu128** on an **NVIDIA RTX 5060 (8 GB, sm_120 Blackwell)**,
  Python 3.12. The default `pip install laya` pulls CPU-only torch; the cu128
  build is required for the GPU on this card.

## What was built

- `src/advisor/laya_model.py` — `LayaAdvisor`, wrapping `laya.load(...).predict`
  into the trees' predict/predict-proba shape. Pure helpers (list→dict question
  conversion, probabilities→ACTIONS vector, answer parsing, reference-action
  extraction) are separated out and unit-tested without the heavy dep.
- `scripts/evaluate_laya.py` — evaluates a checkpoint on the `split==test`
  (shifted) mix with the shared `advisor.metrics.evaluate`, writes
  `docs/week5-results.json` in the Week-4 JSON structure, prints the side-by-side
  table. `--limit` for a CPU sanity slice, `--model-id` to point at a fine-tuned
  checkpoint.
- `scripts/finetune_laya.py` — fine-tunes on the **train split only** via
  `laya.train.finetune` (RLCD loss; `expected` → hard target, `gold` → soft
  teacher target; an internal calibration slice fits per-type temperatures).
- `tests/test_laya_model.py`, `tests/test_evaluate_laya.py` — guarded model
  tests (skip without `laya`, like the DB tests skip without Postgres) plus
  unguarded pure-logic tests that run everywhere.

## Real-API decisions (the "reality check", resolved against the shipped package)

Confirmed by loading the published checkpoint and running one dataset row, not
assumed from the docs:

1. **`questions` is a dict, not a list.** `agent.predict(state, questions)` wants
   `{name: question}`; the committed JSONL stores a one-element list. The adapter
   converts list→dict under the key `"action"`. Fine-tuning needs the same
   reshape **plus** re-keying `gold`/`expected` as dicts, and wrapping each gold
   distribution as `{"probabilities": {...}}` (what `laya.train.target_from_gold`
   reads) — without that wrap, all 280 train near-tie rows were silently skipped
   as `invalid_target`; with it, all 432 train rows are used.
2. **Output shape:** `result["answers"]["action"]` carries `choice` (top label),
   `probabilities` (a dict over the *legal* options only), and
   `answer_confidence` (= prob of the chosen action). We map `probabilities` into
   the `(4,)` ACTIONS-ordered vector with illegal slots = 0.0 — identical layout
   to the trees' `apply_mask` output, so Brier/ECE are computed the same way.
3. **The checkpoint ships uncalibrated temperatures** (a runtime warning:
   values outside `[0.5, 5]`). Zero-shot confidence is therefore not reliable;
   the fine-tune step re-fits temperatures on a train-only calibration slice.

## Results — macro-F1 on the held-out shifted mix

| Method | macro-F1 (held-out) | Notes |
|--------|--------------------:|-------|
| no-index baseline | 0.384 | always NO-OP/DROP |
| rule-based baseline | 0.493 | the bar to beat |
| **Random Forest** | **0.861 ± 0.002** | Week 4 |
| **XGBoost** | **0.851 ± 0.002** | Week 4 |
| Laya — zero-shot | 0.345 | base `typed-decisions` checkpoint, point estimate |
| Laya — fine-tuned | 0.466 | head-only fine-tune on the train mix, point estimate |

A single Laya pass is deterministic, so both Laya rows are point estimates (no
seed variance), unlike the trees' seed-averaged numbers.

## Per-action detail (held-out shifted mix)

Zero-shot Laya **collapses to one action per state** — NO-OP for every absent
row, KEEP for every present row — so CREATE and DROP get zero recall:

| Action | P | R | F1 | n |
|--------|--:|--:|---:|--:|
| CREATE | 0.000 | 0.000 | 0.000 | 73 |
| NO-OP | 0.662 | 1.000 | 0.797 | 143 |
| KEEP | 0.412 | 1.000 | 0.584 | 89 |
| DROP | 0.000 | 0.000 | 0.000 | 127 |

Fine-tuning breaks the collapse — all four actions now fire — but recall on the
"index is bad / un-index" side (CREATE, KEEP) stays weak:

| Action | P | R | F1 | n |
|--------|--:|--:|---:|--:|
| CREATE | 0.611 | 0.151 | 0.242 | 73 |
| NO-OP | 0.687 | 0.951 | 0.798 | 143 |
| KEEP | 0.316 | 0.337 | 0.326 | 89 |
| DROP | 0.512 | 0.488 | 0.500 | 127 |

## Calibration

| Model | Brier (↓) | ECE (↓) |
|-------|----------:|--------:|
| Random Forest | 0.176 | 0.024 |
| XGBoost | 0.193 | 0.048 |
| Laya — zero-shot | 0.545 | 0.141 |
| Laya — fine-tuned | 0.498 | 0.063 |

Fine-tuning roughly halves Laya's ECE (0.141 → 0.063), so after fine-tuning its
confidence is close to the trees' calibration quality — but its Brier stays high
because the argmax predictions are still often wrong.

## Verdict

**Laya is not competitive with the classical tabular models on action-prediction
accuracy under this setup.** Zero-shot it scores 0.345 macro-F1 — below even the
rule-based baseline (0.493) — and a head-only fine-tune lifts it to 0.466, still
below the baseline and ~0.39 macro-F1 short of Random Forest (0.861). Against the
spec's three "good result" criteria, Laya fails the first (match/beat the
rule-based baseline on macro-F1) even after fine-tuning; it does reach
tree-level **calibration** (ECE 0.063) once fine-tuned.

Fine-tuning helped and in the right directions — it broke the single-action
collapse, brought all four actions into play, and fixed calibration — which
shows the model *can* learn the reference policy's structure from this data; it
just doesn't reach the accuracy a tree gets from the raw tabular features.

## Honest limitations / what remains

- **Point estimates.** One deterministic pass each; no seed band like the trees'.
- **Modest data + head-only fine-tune.** Only ~390 train items (~351 effective
  confidence-weighted). We froze the encoder and trained only the decision head:
  a full-encoder fine-tune OOM'd at the checkpoint-save step on this 8 GB card,
  and full fine-tuning on so few samples risks overfitting anyway. A larger /
  more-confident dataset (the archetype generator can produce more confident
  rows) and a full fine-tune on a bigger GPU are the obvious next levers — a
  stronger Laya number may well be reachable and is **not** claimed to be ruled
  out by this result.
- **Temperature clamp.** The fine-tune's fitted choice temperature hit the
  `[0.5, 5]` clamp on only 43 calibration items — calibration is fit on little
  data; treat the ECE as indicative.
- **Accuracy is one of two dimensions.** The real-database-outcome comparison
  (net cost vs. no-index / rule-based on the held-out mix) is Week 6 and is not
  addressed here. A method is not judged on accuracy alone.
- **Reference policy, not ground truth.** As in Week 4, these are agreement with
  the declared-objective reference action, not absolute correctness.

## Checkpoint

The fine-tuned checkpoint is written to `models/laya-indexadvisor/`
(`model.safetensors` ~800 MB) and is **not committed** (weights don't belong in
git; `models/` should be gitignored). Re-create it with the `finetune_laya.py`
command above. It was not pushed to the HF Hub (no token configured); push is
optional and left for Week 6 if a shareable checkpoint is wanted.

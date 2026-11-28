# Week 4 — Classical Models: Results

**The first real *results*: an accuracy comparison on the workload-mix holdout.**
This documents what was trained, the decisions made, and the measured numbers
for the non-learned baselines, Random Forest, and XGBoost against the reference
action under the declared cost objective (`docs/experiment-spec.md`).

Reproduce:

```bash
python scripts/train_classical.py --json docs/week4-results.json
```

CPU-only; reads the committed `data/decisions_v2.csv`, no database needed. The
machine-readable numbers are in `docs/week4-results.json`.

## What was built

- `src/advisor/models.py` — `ClassicalAdvisor` wrapping `RandomForestClassifier`
  and `XGBClassifier`, with dataset assembly, label coding, and legal-action
  masking.
- `src/advisor/metrics.py` — macro-F1, per-action precision/recall, and
  calibration (multiclass Brier + ECE), the success criteria from the spec.
- `scripts/train_classical.py` — benchmarks the baselines on v2, trains both
  learned models, and reports CV variance on train plus the held-out score over
  seeds.
- `tests/test_models.py` — 19 DB-independent tests (feature/label contract,
  masking, weighted fit, split-by-mix, metric edge cases).

## Decisions (made explicit, per the handoff)

1. **Feature set = the 11 decision-state fields** (`advisor.state.FEATURE_FIELDS`),
   nothing else. This is the same state the Laya view serializes, so the tabular
   model cannot drift from it.
2. **Identifiers dropped, construction knobs excluded.** `scenario_id`, `table`,
   `column` are row keys, not signal; one-hot-encoding `table`/`column` would let
   a tree memorize which physical column gets which action. `start_state` is
   already carried by `index_exists`. `archetype` is **deliberately excluded**:
   it is a label-generation knob a real advisor does not observe at decision
   time, so feeding it in would leak the regime that produced the label.
3. **Legal-action masking at inference.** The action set is state-conditioned
   (absent ⇒ {CREATE, NO-OP}, present ⇒ {KEEP, DROP}). Models are trained on all
   four classes, but at predict time illegal-action probabilities are zeroed and
   renormalized, mirroring the rule-based baseline and the Laya `choice`
   question whose `criteria` are exactly the legal actions. Every method is
   judged on the same legal choice.
4. **Train with `sample_weight` = confidence.** Only 304/864 labels are
   confident; the rest are measured near-ties. Confidence weighting makes the
   models learn most from decisive decisions instead of memorizing coin-flips.
5. **Holdout is by workload mix** (`split` column): train on the `baseline` mix
   (432 rows), test on the held-out `shifted` mix (432 rows). No random split —
   that would leak workload structure across train and test.

## Results — macro-F1 on the held-out shifted mix

| Method | macro-F1 (held-out) | Notes |
|--------|--------------------:|-------|
| no-index baseline | 0.384 | always NO-OP/DROP; misses every CREATE/KEEP |
| rule-based baseline | **0.493** | the bar to beat |
| **Random Forest** | **0.861 ± 0.002** | CV on train 0.864 ± 0.023 |
| **XGBoost** | **0.851 ± 0.002** | CV on train 0.837 ± 0.033 |

Variance is reported two ways (the dataset is modest): 5-fold stratified CV on
the train mix, and the held-out score averaged over 5 seeds (± is the seed std).

Both learned models clear the first success criterion decisively — they beat the
rule-based baseline by ~0.36 macro-F1 — and the held-out number matching the
train-CV number means the gain is not overfitting to the baseline mix: the
models generalize across the mix shift.

## Per-action detail (seed 0, held-out shifted mix)

Random Forest:

| Action | Precision | Recall | F1 | n |
|--------|----------:|-------:|---:|--:|
| CREATE | 0.782 | 0.836 | 0.808 | 73 |
| NO-OP | 0.913 | 0.881 | 0.897 | 143 |
| KEEP | 0.802 | 0.910 | 0.853 | 89 |
| DROP | 0.930 | 0.843 | 0.884 | 127 |

XGBoost:

| Action | Precision | Recall | F1 | n |
|--------|----------:|-------:|---:|--:|
| CREATE | 0.979 | 0.644 | 0.777 | 73 |
| NO-OP | 0.845 | 0.993 | 0.913 | 143 |
| KEEP | 0.806 | 0.888 | 0.845 | 89 |
| DROP | 0.915 | 0.850 | 0.882 | 127 |

No action collapses — every class has F1 ≥ 0.78 for RF and ≥ 0.78 for XGBoost.
The rule-based baseline, by contrast, nearly never fires DROP correctly on the
shifted mix (DROP F1 = 0.046): it was tuned for the read-heavy baseline mix and
does not adapt when writes rise, which is exactly the generalization gap a
learned model is supposed to close.

## Calibration

| Model | Brier (↓) | ECE (↓) |
|-------|----------:|--------:|
| Random Forest | 0.176 | 0.024 |
| XGBoost | 0.193 | 0.048 |

Both report reasonably calibrated confidence (ECE under 0.05 on the masked,
renormalized probabilities), so the third success criterion — confidence tracks
correctness — is met without post-hoc calibration. Brier/ECE are computed on the
legal-masked probability vector, the same probabilities the model would hand a
downstream policy.

## Honest limitations

- The macro-F1 gap over the rule-based baseline is large partly *because* the
  baseline is a fixed threshold rule that does not adapt across the mix shift.
  That is a fair comparison (the baseline is the stated bar), but the headline
  gap reflects baseline brittleness as much as model strength.
- Labels are a reference policy under a declared objective, not ground truth
  (spec, §Reference Policy). These numbers are *agreement with that policy*, not
  an absolute "correctness".
- Accuracy is only the first of the two success dimensions. The **real database
  outcome** comparison (net cost vs. no-index and rule-based on the held-out
  mix) is still owed — Week 6's end-to-end comparison — and a method is not
  "good" on accuracy alone.
- The dataset is modest (~351 effective confidence-weighted samples). The low
  seed variance (±0.002) is reassuring, but the CV spread on train (±0.02–0.03)
  is the more honest estimate of run-to-run variability.

## What this sets up for Week 5

These two models are the classical bar Laya must match. The same
`advisor.metrics.evaluate` and the same held-out mix give Laya an
apples-to-apples macro-F1 / per-action / calibration comparison; the Laya view
of each row (`state` + typed `choice` question) is already emitted in
`data/decisions_v2.jsonl`.

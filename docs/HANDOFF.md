# Project Handoff — State & Next Task

**Read this first in a new session.** It captures where the project stands, the
key decisions already made, and exactly what to do next, with pointers to the
detailed logs.

Project: *Evaluating Jev-Like Decision Models for Adaptive Index Lifecycle
Management* (Jeff Huang, John Yun). Repo: `index-advisor` on GitHub
(`johnyun8931/CS257-final-proj`), trunk-based on `main`.

---

## Where we are

Weeks 1–6 are complete. We have a running measurement pipeline, a **trainable
labeled dataset**, the Week-4 classical results, the Week-5 Laya evaluation, and
now the **Week-6 real-database-outcome comparison**: RF and XGBoost beat both
baselines on measured net cost, satisfying the spec's second success criterion.
Both dimensions are settled. The only remaining deliverable is the **report/demo
(deferred, out of scope for the runs so far)**.

| Week | Deliverable | State |
|------|-------------|-------|
| 1 | Experiment spec + skeleton | done |
| 2 | Replay + feature extraction + decision-state | done |
| 3 | Controlled labeling + baselines | done |
| 4 | Train Random Forest + XGBoost + holdouts | done |
| 5 | Evaluate / fine-tune Laya (LoRA optional) | done |
| 6 | End-to-end real-database-outcome comparison | done |
| — | Final report / demo | **deferred** |
| 6.1 | Adaptive closed-loop controller (Tier 1) | planned (`plans/Week 6.1 Plan.md`) |

Tests: **146 total** (129 run without a DB; 17 are DB-backed, marked
`@pytest.mark.db`, skip when no Postgres). The Laya-dependent tests also skip
when `laya` is not installed (same pattern). `ruff` clean.

### Week 4 results (held-out shifted mix, macro-F1)

| Method | macro-F1 | |
|--------|---------:|--|
| no-index baseline | 0.384 | |
| rule-based baseline | 0.493 | the bar |
| Random Forest | **0.861 ± 0.002** | CV 0.864 ± 0.023 |
| XGBoost | **0.851 ± 0.002** | CV 0.837 ± 0.033 |

Both learned models are well-calibrated (ECE ≤ 0.05) and no action collapses.
Full write-up: **`docs/week4-findings.md`**; numbers: `docs/week4-results.json`.
Reproduce: `python scripts/train_classical.py`.

### Week 5 results (Laya, same held-out shifted mix, macro-F1)

| Method | macro-F1 | ECE | |
|--------|---------:|----:|--|
| Laya — zero-shot | 0.345 | 0.141 | base checkpoint collapses to 1 action/state |
| Laya — fine-tuned | 0.466 | 0.063 | head-only fine-tune on the train mix |

**Verdict: Laya is NOT competitive with RF/XGBoost on action accuracy.** It is
below the rule-based baseline (0.493) even after fine-tuning, ~0.39 macro-F1
short of Random Forest. Fine-tuning broke the single-action collapse and reached
tree-level calibration (ECE 0.063), so the model *can* learn the policy's
structure — it just doesn't reach tree accuracy from this modest dataset with a
head-only fine-tune. Full write-up + honest limitations: **`docs/week5-findings.md`**;
numbers: `docs/week5-results.json`. Reproduce: `scripts/evaluate_laya.py` and
`scripts/finetune_laya.py` (see that doc for the exact commands + environment).

### Week 6 results (real DB outcomes, held-out shifted mix, net cost — lower is better)

| Method | net cost | Δ vs no-index | Δ vs rule-based | meets spec? |
|--------|---------:|--------------:|----------------:|:-----------:|
| no-index baseline | 0.1540 | — | +0.0323 | reference |
| rule-based baseline | 0.1217 | −0.0323 | — | reference |
| Random Forest | **0.1126** | −0.0414 | −0.0091 | **yes** |
| XGBoost | **0.1123** | −0.0417 | −0.0094 | **yes** |

**Both learned models beat the better baseline (rule-based) on measured net
cost**, so they satisfy the spec's second "good result" criterion — and they win
*both* dimensions (accuracy in Week 4, cost here). Mechanism (from the raw
components): rule-based cuts reads hardest but overspends on storage (1.08 GB)
and build (18s) by over-indexing; RF/XGBoost get ~the same read gain at ~half
the storage/build by indexing more selectively. Measured on live Postgres 16
(432 held-out candidates, repeats=4, qpp=25). Full write-up + honest limits
(thin scalar margin, near-tie noise): **`docs/week6-findings.md`**; numbers:
`docs/week6-results.json`. Reproduce: `python scripts/compare_outcomes.py`
(needs a live DB — see that doc).

---

## The dataset (what Week 4 trains on)

Two versions exist. **Use v2.**

- `data/decisions_v2.csv` — 864 rows, tabular (for scikit-learn / XGBoost).
- `data/decisions_v2.jsonl` — 864 lines, Laya `laya-train` format (`state`,
  `questions`, and `expected` or `gold` per line) for Week 5.
- `data/decisions.csv` / `.jsonl` — the OLD 384-row dataset (partner's commit).
  Superseded; do not train on it.

> Both `data/*` files are force-added past `.gitignore`, so they are in the repo.

### v2 CSV columns

Identifiers/context: `scenario_id, table, column, mix, mix_variant, archetype,
start_state, scale, split`.

Features (model inputs): `query_frequency, est_selectivity, est_cardinality,
explain_startup_cost, explain_total_cost, explain_plan_rows, index_exists,
index_scans_observed, index_size_bytes, workload_write_rate, column_write_rate`.

Label + training signal: `reference_action` (CREATE/KEEP/DROP/NO-OP),
`confident` (bool), `benefit_delta`, `confidence`, `sample_weight`
(= confidence), and per-action probabilities `prob_CREATE / prob_NO-OP /
prob_KEEP / prob_DROP`.

### Key facts about the labels (don't re-learn these the hard way)

- **Labels are a *reference policy* under a declared cost objective, not ground
  truth.** See `docs/experiment-spec.md`.
- **Train with `sample_weight`** (= `confidence`) so near-ties don't dominate,
  and/or use the `gold` soft-label probabilities. Only 304/864 labels are
  "confident"; the rest are measured near-ties. Effective (confidence-weighted)
  sample count ≈ 351.
- **Holdout is by workload mix:** `split` column (train vs test); the `shifted`
  mix is the held-out test set. Keep that split — do not random-split, or
  train/test will share workload structure.
- All four actions are represented: CREATE 149, KEEP 192, DROP 240, NO-OP 283.

Full rationale and old-vs-v2 numbers: **`docs/dataset-v2-findings.md`**.

---

## NEXT TASK — the final report/demo (deferred), or the Week-6.1 adaptive extension

Both success dimensions are now settled: RF/XGBoost win action accuracy (Week 4)
**and** measured net cost (Week 6); Laya is not competitive (Week 5). The core
study is complete. Two things remain, both optional / previously deferred:

1. **Final report + demo (the one explicitly deferred deliverable).** Fold Week-4
   accuracy + Week-5 Laya + Week-6 outcomes into the paper/demo. Nothing new to
   measure — all numbers are in `docs/week{4,5,6}-findings.md` + the matching
   `*-results.json`. The honest headline: *the tractable tabular models (RF /
   XGBoost) are the best advisors on both dimensions; the typed decision model
   (Laya) is not competitive at this data/compute scale.* Deadlines: code 12/3,
   paper 12/4.

2. **Week 6.1 — adaptive closed-loop controller (Tier 1).** A planned extension
   (`plans/Week 6.1 Plan.md`): wrap the trained RF/XGBoost in a loop over a
   time-varying workload, scored on cumulative cost with index-churn charged.
   Pre-flight already passed (`scripts/preflight_adaptive.py`): the models decide
   fine from pre-index-observable features; the loop must warm present
   candidates' usage stats (XGBoost needs it). This deviates from the original
   "is Laya better?" question toward "adaptive ML vs. a baseline DB under drift."

### If you want a stronger Laya number first (optional)
The Week-5 Laya result is a head-only fine-tune on ~390 items. Levers, in order:
more confident training rows (the archetype generator can produce them), a
full-encoder fine-tune on a bigger GPU (the 8 GB card OOM'd at checkpoint save),
and a longer fine-tune. None are required; the honest current verdict stands.
To fold a GPU-produced Laya into the Week-6 cost table, emit a per-row
predictions CSV (`scenario_id,table,column,predicted_action`) and pass it via
`python scripts/compare_outcomes.py --laya-preds <csv> --score-only`.

---

## How to run things (environment)

DB-backed work needs a reachable PostgreSQL 16 with `pg_stat_statements`
preloaded and `autovacuum=off`. Week 4 training itself is **CPU-only and needs
no database** — it reads the committed CSV. A DB is only needed to *regenerate*
the dataset.

```bash
pip install -e .[dev]           # deps: psycopg, pandas, scikit-learn, xgboost, pyyaml, pytest, ruff
ruff check . ; pytest           # DB tests skip without a server

# (only if regenerating the dataset) start Postgres:
docker run -d --name pg -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 postgres:16 \
  -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
```

Windows / PowerShell gotchas learned this project:
- Set the disposable DB name with `$env:INDEX_ADVISOR_DB = "..."` before running
  DB scripts.
- Long background runs: launch via `Start-Process powershell -File run.ps1`
  (the wrapper sets env vars internally). `Tee-Object` logs stay **buffered and
  look empty until the process exits** — judge progress by DB activity, not the
  log. The script holds all results in memory and writes output only at the end
  (no checkpointing), so **do not sleep the machine mid-run** (monitor-off is
  fine; system sleep pauses/риsks the run).

---

## Decisions & findings already locked in (so you don't redo them)

- **Measurement protocol** (server-side `pg_stat_statements`, warm-up + measured
  phases, median+spread, differential A/B): authoritative, see Week 2 plan and
  `src/advisor/replay.py`.
- **Cost-score bounds are calibrated** to scales 0.1/0.3 (`config/cost_score.yaml`
  via `scripts/calibrate_bounds.py`). If scenario scales change, recalibrate or
  labels degenerate.
- **Near-ties are mostly real, not noise.** "Measure harder" did NOT help;
  workload *focus* did. That's why the generator has three **archetypes**
  (`blended`, `focused_read`, `write_indexed`) — see `docs/dataset-v2-findings.md`
  and `research/SYNTHESIS.md`.
- **`column_write_rate`** was added because `workload_write_rate` (all writes)
  couldn't distinguish decisions whose correct action depends on whether writes
  hit the *indexed* column.
- Literature review (what others do, how to improve the dataset): the 10 papers
  in `research/` with `research/SYNTHESIS.md` as the actionable summary.
  Not-yet-applied synthesis ideas: adaptive measurement budget by uncertainty,
  HypoPG what-if triage, drift-based scenario generation.
- **Week 4 modeling decisions (locked in, see `docs/week4-findings.md`):**
  features = the 11 `state.FEATURE_FIELDS` only; identifiers and `archetype` /
  `start_state` excluded (`archetype` would leak the label-generation regime);
  predictions **masked to the legal action set** per `index_exists`, mirroring
  the Laya `choice` criteria; trained with `sample_weight` = confidence; holdout
  by mix (train=baseline, test=shifted). Macro-F1 averages over all four actions
  (spec wording), so a 2-of-4-action slice tops out at 0.5 by construction.
- **Week 5 Laya decisions (locked in, see `docs/week5-findings.md`):**
  used Laya **0.5.7** (pin bumped from the stale `0.1.0`) with the
  `typed-decisions` checkpoint; real API is `agent.predict(state, questions)`
  with `questions` as a **dict** and output at `result["answers"]["action"]`
  (`choice` / `probabilities` / `answer_confidence`). The adapter
  (`laya_model.py`) converts the committed list-form questions → dict and maps
  Laya's legal-only probabilities into the same `(n,4)` ACTIONS vector the trees
  use. Fine-tune (`finetune_laya.py`) uses `laya.train.finetune` on the **train
  split only**, re-keying `gold`/`expected` to dicts and wrapping gold as
  `{"probabilities": …}` (else near-tie rows are silently dropped). Fine-tune was
  **head-only** (`freeze_encoder`) — a full-encoder run OOM'd at checkpoint save
  on the 8 GB RTX 5060. GPU needs a **cu128 torch** build (Blackwell sm_120); the
  default `pip install laya` pulls CPU-only torch.

## Key files map

```
config/        schema.sql, workload.yaml, candidates.yaml, cost_score.yaml,
               scenarios.yaml, baselines.yaml
src/advisor/   db, schema_loader, workload, candidates, cost (W1)
               replay, features, state (W2)
               scenarios, labeler, baselines, sensitivity (W3)
               models, metrics (W4)
               laya_model (W5)
               outcomes, recommend (W6)
scripts/       init_db, run_replay (W2), calibrate_bounds, generate_labels (W3)
               train_classical (W4)
               evaluate_laya, finetune_laya (W5)
               compare_outcomes (W6), preflight_adaptive (W6.1 pre-flight)
data/          decisions_v2.csv / .jsonl  <- TRAIN ON THESE
               week6_state_costs.csv  <- measured state-cost cache (gitignored, W6)
models/        laya-indexadvisor/  <- fine-tuned Laya checkpoint (gitignored, W5)
docs/          experiment-spec.md, dataset-v2-findings.md, week4-findings.md,
               week4-results.json, week5-findings.md, week5-results.json,
               week6-findings.md, week6-results.json,
               HANDOFF.md (this), milestone1-report.html/.pdf (uncommitted)
research/      01..10 paper logs + SYNTHESIS.md
plans/         General + Week 1–5 plans, Week 6, Week 6.1
tests/         pytest suite (146 tests; DB tests skip without a server, Laya
               tests skip without the `laya` dep)
```

## Open / deferred items

- Milestone-1 report (`docs/milestone1-report.html/.pdf`) is generated but
  **left uncommitted** by choice.
- Dataset is modest (~351 effective samples); fine for a *comparative* study and
  RF/XGBoost, borderline for Laya fine-tuning (Week 5 may want more confident
  rows — the archetype generator can produce them).
- `write_indexed` labels top out around ~0.47 confidence (the "index is bad"
  signal is inherently weaker than the "index is good" one). Documented, not a bug.

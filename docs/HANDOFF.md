# Project Handoff — State & Next Task

**Read this first in a new session.** It captures where the project stands, the
key decisions already made, and exactly what to do next, with pointers to the
detailed logs.

Project: *Evaluating Jev-Like Decision Models for Adaptive Index Lifecycle
Management* (Jeff Huang, John Yun). Repo: `index-advisor` on GitHub
(`johnyun8931/CS257-final-proj`), trunk-based on `main`.

---

## Where we are

Weeks 1–4 are complete. We have a running measurement pipeline, a **trainable
labeled dataset**, and the **first real results**: Random Forest and XGBoost
both beat the rule-based baseline decisively on the held-out mix. The next work
is Week 5: evaluate / fine-tune Laya against those classical models.

| Week | Deliverable | State |
|------|-------------|-------|
| 1 | Experiment spec + skeleton | done |
| 2 | Replay + feature extraction + decision-state | done |
| 3 | Controlled labeling + baselines | done |
| 4 | Train Random Forest + XGBoost + holdouts | done |
| 5 | Evaluate / fine-tune Laya (LoRA optional) | **NEXT** |
| 6 | End-to-end comparison + report/demo | planned |

Tests: **111 total** (95 run without a DB; 16 are DB-backed, marked
`@pytest.mark.db`, skip when no Postgres). `ruff` clean. `main` is in sync with
`origin/main`.

### Week 4 results (held-out shifted mix, macro-F1)

| Method | macro-F1 | |
|--------|---------:|--|
| no-index baseline | 0.384 | |
| rule-based baseline | 0.493 | the bar |
| Random Forest | **0.861 ± 0.002** | CV 0.864 ± 0.023 |
| XGBoost | **0.851 ± 0.002** | CV 0.837 ± 0.033 |

Both learned models are well-calibrated (ECE ≤ 0.05) and no action collapses.
Full write-up: **`docs/week4-findings.md`**; machine-readable numbers:
`docs/week4-results.json`. Reproduce: `python scripts/train_classical.py`.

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

## NEXT TASK — Week 5: evaluate / fine-tune Laya vs. the classical models

Goal: find out whether the Jev-like typed decision model (Laya) is competitive
with the classical bar set in Week 4 (RF 0.861, XGBoost 0.851 macro-F1 on the
held-out `shifted` mix).

1. **Install the Laya dep**: `pip install -e .[laya]` (optional extra, already
   declared in `pyproject.toml`). Week 4 did not need it; Week 5 does.
2. **Feed Laya the committed Laya view** in `data/decisions_v2.jsonl` — each line
   is already a `{state, questions}` payload whose `questions[0].criteria` are
   exactly the legal actions for that row's index state (built in
   `src/advisor/state.py`, no drift from the tabular view the trees used).
3. **Evaluate on the SAME held-out mix.** The `split` column is in the CSV; the
   JSONL lines are in the same row order, so filter to `split==test` the same
   way. Reuse `advisor.metrics.evaluate(...)` so Laya gets an apples-to-apples
   macro-F1 / per-action / calibration (Brier + ECE) comparison against the
   Week-4 table. Laya's typed `choice` already restricts to legal actions, so no
   extra masking is needed on its side — but score it with the same
   `ACTIONS`-ordered probability layout.
4. **Optionally fine-tune (LoRA).** The dataset is borderline for fine-tuning
   (~351 effective samples); if few-shot / zero-shot Laya is already close,
   report that. If fine-tuning, use the `expected` (confident) lines as hard
   labels and the `gold` soft-label probabilities for near-ties, exactly as the
   JSONL emits them. The 304 confident rows make a clean few-shot demo pool.
5. **Report** into `docs/week5-findings.md` + a results JSON, matching the Week-4
   format, and update this HANDOFF. Suggested code location:
   `scripts/evaluate_laya.py` + `src/advisor/laya_model.py`,
   `tests/test_laya_model.py` (guard Laya-dependent tests so the suite stays
   green without the optional dep, the way DB tests skip without Postgres).

Deliverable for Week 5: Laya's macro-F1 / per-action / calibration on the held-
out mix, placed next to RF and XGBoost, with a stated verdict on whether Laya is
competitive with the classical tabular models.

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

## Key files map

```
config/        schema.sql, workload.yaml, candidates.yaml, cost_score.yaml,
               scenarios.yaml, baselines.yaml
src/advisor/   db, schema_loader, workload, candidates, cost (W1)
               replay, features, state (W2)
               scenarios, labeler, baselines, sensitivity (W3)
               models, metrics (W4)
scripts/       init_db, run_replay (W2), calibrate_bounds, generate_labels (W3)
               train_classical (W4)
data/          decisions_v2.csv / .jsonl  <- TRAIN ON THESE
docs/          experiment-spec.md, dataset-v2-findings.md, week4-findings.md,
               week4-results.json, HANDOFF.md (this),
               milestone1-report.html/.pdf (uncommitted, local only)
research/      01..10 paper logs + SYNTHESIS.md
plans/         General + Week 1–3 plans
tests/         pytest suite (111 tests; DB tests skip without a server)
```

## Open / deferred items

- Milestone-1 report (`docs/milestone1-report.html/.pdf`) is generated but
  **left uncommitted** by choice.
- Dataset is modest (~351 effective samples); fine for a *comparative* study and
  RF/XGBoost, borderline for Laya fine-tuning (Week 5 may want more confident
  rows — the archetype generator can produce them).
- `write_indexed` labels top out around ~0.47 confidence (the "index is bad"
  signal is inherently weaker than the "index is good" one). Documented, not a bug.

# Project Handoff — State & Next Task

**Read this first in a new session.** It captures where the project stands, the
key decisions already made, and exactly what to do next, with pointers to the
detailed logs.

Project: *Evaluating Jev-Like Decision Models for Adaptive Index Lifecycle
Management* (Jeff Huang, John Yun). Repo: `index-advisor` on GitHub
(`johnyun8931/CS257-final-proj`), trunk-based on `main`.

---

## Where we are

Weeks 1–3 are complete (~60%, Milestone 1 substrate). We have a running
measurement pipeline and a **trainable labeled dataset**. The next work is
Week 4: train the classical models.

| Week | Deliverable | State |
|------|-------------|-------|
| 1 | Experiment spec + skeleton | done |
| 2 | Replay + feature extraction + decision-state | done |
| 3 | Controlled labeling + baselines | done |
| 4 | Train Random Forest + XGBoost + holdouts | **NEXT** |
| 5 | Evaluate / fine-tune Laya (LoRA optional) | planned |
| 6 | End-to-end comparison + report/demo | planned |

Tests: **92 total** (76 run without a DB; 16 are DB-backed, marked `@pytest.mark.db`,
skip when no Postgres). `ruff` clean. `main` is in sync with `origin/main`.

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

## NEXT TASK — Week 4: train the classical baselines + models

Goal: turn the dataset into the first real *results* — the accuracy comparison.

1. **Benchmark the non-learned baselines on v2 first** (the bar to beat). The
   advisors exist in `src/advisor/baselines.py` (`NoIndexAdvisor`,
   `RuleBasedAdvisor`). Run them over the v2 rows and report their macro-F1 /
   per-action agreement with `reference_action`. No training needed — quick.
2. **Train Random Forest and XGBoost** (both deps already pinned in
   `pyproject.toml`) on the v2 tabular features to predict `reference_action`.
   - Respect the `split` column (train on `split==train`, test on `split==test`).
   - Pass `sample_weight` into `.fit(...)`.
   - Encode `index_exists` (bool) and, if used, `start_state`/`archetype`
     (categorical). Drop pure identifiers (`scenario_id`, `table`, `column`)
     from the feature matrix or one-hot them deliberately — decide and document.
3. **Report** macro-F1, per-action precision/recall, and probability
   calibration (success criteria in `docs/experiment-spec.md`). Report variance
   (cross-validation / multiple seeds), not just a point estimate — the dataset
   is modest.
4. Suggested location: `scripts/train_classical.py` + `src/advisor/models.py`,
   with `tests/test_models.py`. Follow existing module/testing conventions.

Deliverable for Week 4: trained RF + boosted-tree models with a reported
accuracy comparison against the baselines, on the mix holdout.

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

## Key files map

```
config/        schema.sql, workload.yaml, candidates.yaml, cost_score.yaml,
               scenarios.yaml, baselines.yaml
src/advisor/   db, schema_loader, workload, candidates, cost (W1)
               replay, features, state (W2)
               scenarios, labeler, baselines, sensitivity (W3)
scripts/       init_db, run_replay (W2), calibrate_bounds, generate_labels (W3)
data/          decisions_v2.csv / .jsonl  <- TRAIN ON THESE
docs/          experiment-spec.md, dataset-v2-findings.md, HANDOFF.md (this),
               milestone1-report.html/.pdf (uncommitted, local only)
research/      01..10 paper logs + SYNTHESIS.md
plans/         General + Week 1–3 plans
tests/         pytest suite (92 tests; DB tests skip without a server)
```

## Open / deferred items

- Milestone-1 report (`docs/milestone1-report.html/.pdf`) is generated but
  **left uncommitted** by choice.
- Dataset is modest (~351 effective samples); fine for a *comparative* study and
  RF/XGBoost, borderline for Laya fine-tuning (Week 5 may want more confident
  rows — the archetype generator can produce them).
- `write_indexed` labels top out around ~0.47 confidence (the "index is bad"
  signal is inherently weaker than the "index is good" one). Documented, not a bug.

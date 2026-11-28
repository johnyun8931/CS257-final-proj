# index-advisor

Evaluating Jev-like typed decision models (**Laya**) for adaptive **PostgreSQL
index lifecycle management** — deciding **CREATE / KEEP / DROP / NO-OP** for
candidate indexes under a changing workload, and comparing Laya against Random
Forest, boosted-tree, and rule-based baselines on both action-prediction
accuracy and real database outcomes.

CS257 final project — Jeff Huang, John Yun.

## Frozen scope

The full experiment specification — research question, success criteria,
schema, workload + frequencies, candidate-index rules, and the cost score — is
in **[docs/experiment-spec.md](docs/experiment-spec.md)**. This is the
authoritative contract for Weeks 2–3.

## Status

| Week | Deliverable                                            | State |
|------|--------------------------------------------------------|-------|
| 1    | Experiment spec + project skeleton                     | done |
| 2    | Workload replay + feature extraction + decision-state  | done |
| 3    | Controlled labeling + baseline advisors                | done |
| 4    | Train Random Forest + boosted trees + holdouts         | done |
| 5    | Evaluate / fine-tune Laya (LoRA optional)              | next |
| 6    | End-to-end tests + report/demo                         | planned |

Milestone-1 (~60% complete) is due 11/3/2026; code 12/3/2026; report 12/4/2026.

**Continuing the project?** Start with **[docs/HANDOFF.md](docs/HANDOFF.md)** —
current state, the trainable dataset (`data/decisions_v2.csv`), the Week-4
results, and the exact next task (Week 5: evaluate / fine-tune Laya against the
classical models).

## Layout

```
config/    schema.sql, workload.yaml, candidates.yaml, cost_score.yaml
           scenarios.yaml, baselines.yaml (Week 3)
src/advisor/  db, schema_loader, workload, candidates, cost (Week 1)
              replay, features, state (Week 2)
              scenarios, labeler, baselines, sensitivity (Week 3)
              models, metrics (Week 4)
scripts/   init_db.py (Week 1), run_replay.py (Week 2),
           generate_labels.py (Week 3), train_classical.py (Week 4)
docs/      experiment-spec.md, week4-findings.md
tests/     pytest suite (DB tests skip when no server is reachable)
```

## Setup

Requires Python 3.10+ and (for database features) a reachable PostgreSQL server.

```bash
python -m venv .venv
. .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -e .[dev]       # add .[laya] from Week 5

cp .env.example .env        # fill in PG connection vars; never commit .env
```

All database work runs against an **isolated, disposable** test database named
by `INDEX_ADVISOR_DB` (default `index_advisor_test`). The tooling creates and
drops that database only; it never touches a shared or production instance.

## Build the database

```bash
python scripts/init_db.py                # full-size seed (~50k / 500k / 2M rows)
python scripts/init_db.py --scale 0.01   # fast 1% miniature
```

Prints the resulting row counts and confirms no candidate (non-PK) indexes
exist yet, so CREATE / NO-OP / KEEP / DROP are all reachable.

## Run a workload scenario (Week 2)

```bash
python scripts/run_replay.py --mix baseline     # measure + dump paired states
python scripts/run_replay.py --mix shifted --scenario-id demo --out data/demo.json
```

This replays the mix under the **measurement protocol** (warm-up then measured
phase, server-side `pg_stat_statements` timing, background-activity controls,
repeat-and-median with spread), extracts each candidate's features, and writes a
scenario artifact under `data/` carrying every candidate's decision state in
**both** views — a flat tabular row and a Laya `{state, questions}` payload —
derived from one canonical dict so the two never drift.

The measurement protocol requires the `pg_stat_statements` extension, which must
be loaded at server start via `shared_preload_libraries`. For a local run:

```bash
docker run -d --name pg -e POSTGRES_PASSWORD=postgres -p 5432:5432 postgres:16 \
  -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
```

Tests that need it skip gracefully when it is not available.

## Generate the labeled decision dataset (Week 3)

This is the full recipe to produce `data/decisions.csv` and
`data/decisions.jsonl` from scratch. The dataset files are **not** committed
(`data/` is gitignored) — every machine regenerates them.

### Prerequisites

**1. Start PostgreSQL with `pg_stat_statements` preloaded.** The measurement
protocol requires this extension (loaded at server start via
`shared_preload_libraries`) and runs with `autovacuum=off`. With Docker:

```bash
docker run -d --name pg -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 postgres:16 \
  -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
```

**2. Point the tooling at it.** Copy `.env.example` to `.env` and set the PG
connection vars (`PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`), or export them in
the shell. The disposable DB name comes from `INDEX_ADVISOR_DB`
(default `index_advisor_test`); each scenario reseeds it, so nothing else is
touched.

> On Windows PowerShell, set a var for the session with
> `$env:INDEX_ADVISOR_DB = "labels_full"` before running the commands below.

### Step 1 — calibrate the cost-score bounds (do this first)

The cost score normalizes each component (read runtime, write overhead, index
storage, build time) into `[0, 1]` using per-component `min/max` bounds in
`config/cost_score.yaml`. Those bounds **must match the scales the dataset uses**
(`config/scenarios.yaml`, currently `0.1`/`0.3`). If they don't, real read
differences get clamped away and the labeler degenerates to "never index"
(all NO-OP / DROP, no CREATE / KEEP). Calibration measures the real ranges and
writes them back:

```bash
python scripts/calibrate_bounds.py --sample 10 --repeats 4 --queries-per-pass 25
```

This labels a representative sample of scenarios and rewrites only the `bounds:`
block of `config/cost_score.yaml` (weights are left untouched). Re-run it only
if you change the scenario scales. Takes several minutes.

### Step 2 — generate the full dataset

```bash
python scripts/generate_labels.py                 # full scenario set (64 scenarios)
python scripts/generate_labels.py --limit 4       # quick smoke (first 4 scenarios)
```

Optional flags: `--repeats` (measured-phase repeats per action, default 3),
`--queries-per-pass`, and `--csv` / `--jsonl` to change the output paths.

**Expect it to take a while** — the full run labels 64 scenarios × 6 candidates
= 384 decisions, and each decision reseeds a mid-size DB (scale 0.1–0.3) and
replays the workload several times. Budget roughly 15–40 minutes depending on the
machine. Run it in the foreground so you can watch the per-scenario progress.

### What it does and produces

For each candidate it runs the **controlled A/B labeler**: it clones the DB
state, applies each allowed action, replays the workload under the Week-2
measurement protocol, scores the outcome with the Week-1 cost objective, and
records the lowest-cost action as the **reference action** — a reference under a
*declared* objective, not objective ground truth. A clear win becomes a confident
`expected` label; a measured near-tie becomes a `gold` probability distribution.

It writes two synchronized views:

- `data/decisions.csv` — tabular features + reference action (+ near-tie
  probabilities) for scikit-learn / XGBoost,
- `data/decisions.jsonl` — Laya `laya-train` schema (`state`, `questions`, and
  `expected` or `gold` per line),

with a train/test holdout by workload mix (the `shifted` mix is held out). The
run also prints the per-action label distribution, confident-vs-near-tie counts,
a no-index / rule-based **baseline-vs-reference** comparison, and a **weight
sensitivity** table showing how many reference labels change under alternative
cost weightings (so the labels' dependence on the weight choice is reported, not
hidden).

### Sanity check

A healthy run shows **all four actions** represented (CREATE / KEEP / DROP /
NO-OP) in the printed distribution. If you see only NO-OP / DROP and zero
CREATE / KEEP, the bounds are stale — re-run Step 1 (calibration) before
regenerating.

## Train the classical models (Week 4)

Turn the labeled dataset into the first accuracy results. This step is
**CPU-only and needs no database** — it reads the committed
`data/decisions_v2.csv`:

```bash
python scripts/train_classical.py                       # prints the comparison
python scripts/train_classical.py --json docs/week4-results.json
```

It benchmarks the non-learned baselines (the bar to beat), trains Random Forest
and XGBoost on the 11 decision-state features, and reports macro-F1, per-action
precision/recall, and probability calibration (Brier + ECE) on the held-out
`shifted` mix — with variance from stratified CV on train and multiple seeds on
the holdout. Training respects the by-mix `split`, passes the per-row confidence
as `sample_weight`, and masks predictions to the legal action set for each row's
index state. Full write-up and the modeling decisions are in
**[docs/week4-findings.md](docs/week4-findings.md)**.

## Tests & linting

```bash
ruff check .
pytest
```

DB-backed tests (`-m db`) skip automatically when no PostgreSQL server is
reachable, so the suite is green locally without a database; CI runs them
against a PostgreSQL service (with `pg_stat_statements` preloaded and
`autovacuum=off`) so the full replay pipeline is exercised on every push.

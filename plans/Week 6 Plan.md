# Week 6 Plan — End-to-End Real-Database-Outcome Comparison

**Project:** Evaluating Jev-Like Decision Models for Adaptive Index Lifecycle Management (Jeff Huang, John Yun)

**Where this sits in the schedule:** Sixth and final week. Weeks 1–3 built the pipeline + labeled dataset; Week 4 produced the classical accuracy results; Week 5 placed Laya next to them. Week 6 is the project's **second success dimension** — real database outcomes — and the deliverable that lets a reader say which advisor actually produces the cheapest database, not just which best reproduces the reference labels.

> **Scope for this run (set by the user).** This plan delivers the **net-cost comparison** (apply each method's recommendations on a live DB, measure, tabulate). The **final paper report / demo write-up is explicitly OUT of scope for this run** — it is deferred. Produce the results artifact + findings doc; do not write the paper.
>
> **Runs on the primary laptop (same box as Week 4), WITH a live Postgres.** Weeks 4–5 read committed files and needed no DB. Week 6 does: it must create/drop indexes and time the workload on a real server. Docker is available here (`docker` on PATH); there is no local Postgres running yet and no `.env`. Task 0 stands one up. No GPU is needed — Week 6 does not run Laya's model; it reuses Laya's already-committed *recommendations* (see Task 2).

---

## Project context (recap)

The project tests whether the **Laya** typed decision model can make effective PostgreSQL index-lifecycle decisions (**CREATE / KEEP / DROP / NO-OP**) versus Random Forest, boosted-tree, and rule-based baselines, judged on **both** (a) action-prediction accuracy and (b) real database outcomes. Weeks 4–5 settled (a):

| Method | macro-F1 (held-out shifted mix) |
|--------|--------------------------------:|
| no-index baseline | 0.384 |
| rule-based baseline | 0.493 |
| Random Forest | **0.861** |
| XGBoost | 0.851 |
| Laya (fine-tuned) | 0.466 |
| Laya (zero-shot) | 0.345 |

Week 6 answers (b): **following each method's recommendations, what is the measured net cost on the held-out mix, vs. the no-index and rule-based baselines?**

---

## What "real database outcome" means (and why Week 6 needs a DB)

The experiment spec's second "good result" criterion: a method's recommendations should yield a **net cost score no worse than the better of {no-index, rule-based}** on a held-out workload mix, with every component reported raw. The cost score (`config/cost_score.yaml`, `src/advisor/cost.py`) combines measured `read_runtime`, `write_overhead`, `index_storage_bytes`, `index_build_time`. Those are **measured on a live Postgres**, not read from the CSV — which is why this week, unlike 4–5, requires a server (Postgres 16, `pg_stat_statements` preloaded, `autovacuum=off`).

---

## The key reuse (do not rebuild the measurement)

The Week-3 labeler already does the exact measurement Week 6 needs, and does it as a **differential A/B**:

- `src/advisor/labeler.py::label_candidate(...)` seeds nothing itself but, for one (scenario, candidate), **measures both distinct resulting index states — PRESENT and ABSENT — once each** under the Week-2 protocol, applies index DDL/build-time *outside* the measured window, reads index storage from the catalog, and scores each state with `CostModel`. It returns per-action `outcomes[action].score` and `.components` (raw).
- For a single-column candidate the resulting state of any action is binary: CREATE/KEEP ⇒ index PRESENT, NO-OP/DROP ⇒ index ABSENT. So **the measured cost of "method M recommends action A for candidate C" is just the score of the resulting state A produces** — already computed inside `label_candidate`.

**Consequence — measure once, score every method:** for each held-out (scenario, candidate), run the labeler's measurement a single time to get `score(PRESENT)` and `score(ABSENT)` (+ raw components). Then every method's net cost is a *lookup-and-sum* over its recommended actions — no re-measuring per method. This is the cheap, correct way to get the comparison and keeps the A/B discipline (all methods scored on the same measured states).

> Reuse `label_candidate` / its measured `outcomes` rather than writing new replay code. If a thin helper is needed to expose "both resulting-state scores for a candidate" cleanly, add it to `labeler.py` next to `label_candidate`, don't duplicate the measurement.

---

## Shared foundations already in place (reuse, do not rebuild)

- **Held-out set:** `split == "test"` (the `shifted` mix) in `data/decisions_v2.csv` / `.jsonl` — 432 rows = the held-out scenarios × candidates. Same holdout Weeks 4–5 reported on. Each row carries `scenario_id`, `table`, `column`, `start_state` (absent/present), `scale`, `mix`.
- **Per-scenario DB setup:** `scripts/generate_labels.py` already has the pattern — `_seed_scenario_db(cfg, scenario)` (`create_test_db` → `apply_schema` → `seed_data` at the scenario's scale/seed) and `_set_start_state(cfg, candidate, start_present)`. Reuse these (import or factor them into a shared helper) so Week-6 scenarios are seeded identically to how the dataset was labeled.
- **Measurement + cost:** `src/advisor/replay.py::measure(...)` (medians + IQR spread), `src/advisor/cost.py::CostModel.load().score(components)` (scalar + normalized + raw + `breakdown()`), `src/advisor/labeler.py` (differential A/B, build time outside the window). **Bounds are calibrated to scales 0.1/0.3** (`config/cost_score.yaml`); do not change scenario scales or the scores denormalize.
- **The advisors / their recommendations:**
  - rule-based + no-index: `src/advisor/baselines.py` (`RuleBasedAdvisor`, `NoIndexAdvisor`), decide from `CandidateFeatures` — reconstruct features from the CSV row exactly as `scripts/train_classical.py::_features_from_row` already does.
  - RF / XGBoost: `src/advisor/models.py` — train on `split==train` (as Week 4), predict on the held-out rows with legal-action masking (`apply_mask`). Reuse `scripts/train_classical.py` helpers (`to_dataset`, `split_frames`, `make_random_forest`, `make_xgboost`).
  - Laya: do **not** re-run the model. Week 5 already wrote Laya's held-out predictions; if `docs/week5-results.json` stores per-row predictions, read them. If it only stores aggregate metrics, have `evaluate_laya.py` dump a per-row `(scenario_id, table, column, predicted_action)` CSV once (one short GPU/CPU pass, or reuse the committed checkpoint) — but the *outcome* scoring itself needs no model. Fine-tuned Laya is the one to carry (0.466), per the Week-5 verdict.
- **Reporting precedent:** `scripts/train_classical.py` + `docs/week4-findings.md` + `docs/week4-results.json`, and `docs/week5-*`. Match that JSON/table shape.

---

## Problem statement

On the held-out `shifted` mix, measure each advisor's realized net cost by applying its recommended index actions to a live Postgres and scoring the resulting states with the declared cost objective, so the methods can be ranked on **database outcomes** and checked against the spec's "net cost no worse than {no-index, rule-based}" criterion — without hiding read/write/storage/build trade-offs behind the scalar, and without re-measuring per method.

## Goals

A live-DB setup path (Task 0); a per-held-out-candidate measurement of both resulting states, cached (Task 1); a scoring step that, for each method, sums its recommended actions' measured costs into a net cost + raw-component breakdown (Task 2); a results artifact `docs/week6-results.json` and a findings doc `docs/week6-findings.md` with the net-cost comparison table and a verdict against the spec criterion (Task 3). Report write-up is deferred (out of scope).

---

## Tasks

### Task 0 — Stand up the live Postgres (one-time, this box)

- **Objective:** A reachable Postgres 16 with `pg_stat_statements` preloaded and `autovacuum=off`, and the tooling pointed at a disposable DB.
- **Implementation guidance:**
  - Start the server (Docker is available here):
    ```bash
    docker run -d --name pg -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres \
      -p 5432:5432 postgres:16 \
      -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
    ```
  - Create `.env` from `.env.example` with `PGHOST/PGPORT/PGUSER/PGPASSWORD`; set the disposable DB name per-session (PowerShell: `$env:INDEX_ADVISOR_DB = "week6"`). All DB work stays on that disposable DB — `create_test_db(..., drop_existing=True)` recreates it per scenario; nothing shared/production is touched.
  - Confirm reachability with `advisor.db.server_available(DBConfig.from_env())` before a long run; bail early with a clear message if false (mirror `scripts/calibrate_bounds.py`).
- **Done when:** `server_available` is True and `pytest -m db` runs the DB-backed tests (instead of skipping).

### Task 1 — Measure both resulting states per held-out candidate (cache)

- **Objective:** For every held-out (scenario, candidate), the measured `score` + raw components of the PRESENT and ABSENT resulting states — the shared ruler all methods are scored against.
- **Implementation guidance:**
  - Rebuild the held-out scenario list from `config/scenarios.yaml` filtered to the `shifted`/`split==test` set (cross-check `scenario_id`s against the CSV so the set matches exactly what Weeks 4–5 tested on).
  - For each scenario: `_seed_scenario_db(cfg, scenario)` once, then per candidate run the labeler measurement to obtain both resulting-state scores (reuse `label_candidate` and read `outcomes[action].score` / `.components`; or a small `measure_both_states(...)` helper factored from it). Use the **same** `repeats` / `queries_per_pass` the dataset used (the `docs/dataset-v2-findings.md` reproduce block: `--repeats 4 --queries-per-pass 25`) so costs are comparable to the labels.
  - Cache results to `data/week6_state_costs.csv` (gitignored like other `data/*` unless force-added): columns `scenario_id, table, column, present_score, absent_score, present_read, present_write, present_storage, present_build, absent_read, absent_write, ...`. Caching means Task 2 (scoring methods) reruns instantly without touching the DB.
  - **Budget/robustness:** this reseeds a mid-size DB per scenario and replays several times — it is the long pole (tens of minutes). Checkpoint the cache incrementally (write per scenario) so a crash doesn't lose the run — the Week-3 scripts held everything in memory and only wrote at the end; do better here. Honor the Windows gotcha in HANDOFF: don't system-sleep mid-run.
- **Test requirements:** a `@pytest.mark.db` test that runs Task 1 on a tiny slice (1–2 scenarios via a `--limit`) and asserts both state scores are present and finite for each candidate. Pure-logic helpers (held-out filtering, cache I/O) unit-tested without a DB.
- **Demo:** print, for one candidate, `score(PRESENT)` vs `score(ABSENT)` with the raw read/write/storage/build breakdown.

### Task 2 — Score each method's recommendations into a net cost

- **Objective:** Per method, the realized net cost of following its recommendations on the held-out mix, with raw components, computed from the Task-1 cache (no DB access).
- **Implementation guidance:**
  - Gather each method's per-held-out-row recommended action:
    - no-index, rule-based: `NoIndexAdvisor` / `RuleBasedAdvisor` over reconstructed `CandidateFeatures`.
    - RF, XGBoost: train on `split==train`, predict (masked) on held-out rows — reuse `train_classical.py` helpers; use a fixed seed and say which (Week 4 used 0 for the detail row).
    - Laya (fine-tuned): read the committed per-row predictions from Week 5 (see "shared foundations"); if absent, emit them once.
  - Map each recommended action → resulting state (CREATE/KEEP ⇒ PRESENT, NO-OP/DROP ⇒ ABSENT) → look up that state's cost in the Task-1 cache. **Net cost = sum (or mean) of per-candidate state scores** across the held-out set; also sum each raw component. Decide and document sum vs. mean (mean is easier to compare to a single-candidate scale; state the choice).
  - Include two references explicitly even though they're also "methods": **all-absent (no-index)** and **rule-based** — these are the bar the spec's criterion compares against.
  - Also report, per method, a **raw-component breakdown** (total read_runtime / write_overhead / storage / build) so a reads-faster-but-writes-slower trade is visible, per the spec and `cost.py::breakdown()`.
- **Test requirements:** unit test the action→state mapping and the net-cost aggregation on a tiny synthetic cache (no DB): e.g. a method that always CREATEs vs. always NO-OPs yields the expected summed scores; mapping respects legality.
- **Demo:** print the net-cost table (method → net score, Δ vs no-index, Δ vs rule-based, raw components).

### Task 3 — Results artifact + findings (NO paper)

- **Objective:** A machine-readable comparison and a short findings doc; the paper/demo is deferred.
- **Implementation guidance:**
  - `scripts/compare_outcomes.py` orchestrates Tasks 1–2 (flags: `--limit`, `--repeats`, `--queries-per-pass`, `--cache`, `--json`), writes `docs/week6-results.json` in the Week-4/5 JSON shape: per method `{ net_cost, raw_components, delta_vs_no_index, delta_vs_rule_based, meets_spec_criterion }`, plus run metadata (repeats, scales, scenario count, cost weights).
  - `docs/week6-findings.md` (findings only, like `week4-findings.md`): the net-cost table, the raw-component breakdown, and a **verdict** per method against the spec's criterion ("net cost no worse than the better of {no-index, rule-based}"). Pair it with the accuracy results so the two dimensions sit together: a method can win accuracy yet lose on cost, or vice-versa — report whichever happens honestly. Note the expected tension to check: RF/XGBoost win *accuracy*; whether that converts to the lowest *measured cost* is the open question this week answers.
  - Update `docs/HANDOFF.md`: mark Week 6 (outcomes) done, note the report is the remaining deferred deliverable, bump test count, add `compare_outcomes.py` + any new module to the file map, add the Week-6 results table.
- **Test requirements:** a guarded smoke test of `compare_outcomes.py --limit 2` asserting a well-formed results dict with all methods and the two reference baselines present.
- **Demo:** the net-cost table + the `meets_spec_criterion` flags; the updated HANDOFF.

---

## Environment & setup (this laptop)

```bash
# from repo root (index-advisor/)
pip install -e .[dev]                 # no laya/GPU needed for Week 6 outcomes

# Task 0: start the DB (Docker available here), then point tooling at it
docker run -d --name pg -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 postgres:16 -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
copy .env.example .env                # fill PGHOST/PGPORT/PGUSER/PGPASSWORD
$env:INDEX_ADVISOR_DB = "week6"        # PowerShell, per session

ruff check . ; pytest                 # DB tests now RUN (not skip)

python scripts/compare_outcomes.py --limit 2        # quick sanity on a couple scenarios
python scripts/compare_outcomes.py --json docs/week6-results.json   # full held-out run
```

**Do not** change scenario scales (bounds are calibrated to 0.1/0.3). **Do not** re-measure per method — measure states once (Task 1), score methods from the cache (Task 2). **Do not** write the paper/demo in this run (deferred).

---

## Risks & gotchas (pre-flight)

- **Long, DB-heavy run.** Task 1 reseeds a mid-size DB per held-out scenario and replays several times. Checkpoint the cache per scenario; expect tens of minutes. Monitor DB activity, not a buffered log (HANDOFF gotcha); don't system-sleep mid-run.
- **Comparability to the labels.** Use the same `repeats` / `queries_per_pass` / scales the v2 dataset used, or the Week-6 costs won't line up with the reference labels. Record the exact values in the results JSON.
- **Measurement noise / near-ties re-appear.** Many held-out decisions were near-ties at label time (small PRESENT-vs-ABSENT gap). Net-cost differences between methods may be within measurement spread for those candidates — report the spread and don't over-claim a tiny net-cost win. This is a legitimate finding, not a failure.
- **Laya predictions provenance.** Prefer reusing Week-5's committed per-row predictions over re-running the model. If re-emitting, use the fine-tuned checkpoint (`models/laya-indexadvisor/`, not committed — regenerate per `week5-findings.md`) and the same `split==test` rows.
- **`pg_stat_statements` must be preloaded at server start**, not just `CREATE EXTENSION`. The Docker `-c shared_preload_libraries=...` flag handles it; a pre-existing server without it will make `measure()` raise `PgStatStatementsUnavailable`.
- **Scope creep toward the paper.** The report is deferred by explicit instruction — stop at results + findings.

## Definition of done

- Live Postgres reachable (Task 0); `pytest -m db` runs rather than skips.
- `scripts/compare_outcomes.py` committed; measures resulting-state costs once (cached) and scores every method (no-index, rule-based, RF, XGBoost, Laya fine-tuned) into a net cost + raw-component breakdown on the held-out `shifted` mix.
- `docs/week6-results.json` + `docs/week6-findings.md` present, with the net-cost comparison table, raw components, and a per-method verdict against the spec's "no worse than {no-index, rule-based}" criterion; accuracy and cost dimensions shown together.
- `docs/HANDOFF.md` updated (Week 6 outcomes done; report noted as the remaining deferred deliverable); ruff clean; suite green (DB tests run locally with the server up, skip in a DB-less CI).
- **Out of scope / not done this run:** the final paper report and demo.

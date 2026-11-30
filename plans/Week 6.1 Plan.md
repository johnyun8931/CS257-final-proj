# Week 6.1 Plan — Adaptive Index Lifecycle Controller (Tier 1)

**Project:** Evaluating Jev-Like Decision Models for Adaptive Index Lifecycle Management (Jeff Huang, John Yun)

**Where this sits in the schedule:** Comes **after** the static Week-6 outcome comparison, as an extension built on top of it (Week 6 is NOT replaced). Sequence: Weeks 1–5 (done) → **Week 6 (static net-cost comparison)** → **Week 6.1 (this — adaptive loop)** → report (deferred, out of scope for both runs).

> **Framing (decided with the user).** The original research question — "is Laya a better decision model?" — is **answered**: Laya is not competitive on accuracy with the limited training resources available (Week 5: fine-tuned 0.466 vs RF 0.861 macro-F1). Week 6.1 deliberately **pivots the contribution** from "which model is best" to "can the *tractable* models (RF / XGBoost), run in an **adaptive closed loop**, beat a baseline database on measured cost as the workload drifts over time?" This reuses the trained models as-is — **no retraining, no new model** — and wraps them in a controller. This is "Tier 1" adaptivity: the model is still a myopic one-shot classifier; the *loop around it* is what makes the system adaptive (it reacts to drift, it does not anticipate).

---

## Pre-flight result (already run — `scripts/preflight_adaptive.py`)

The gating question was: **can the Week-4 models decide from features observable BEFORE an index exists?** (The loop starts from an all-absent DB.) Answer: **yes.**

- Absent-state CREATE/NO-OP accuracy is already ~0.87 (RF 0.866, XGBoost 0.875), decided purely from pre-index features (`index_scans_observed` / `index_size_bytes` are zero on absent rows in training too, so this is in-distribution, not OOD).
- Feature reliance is pre-index-dominant: RF 78% / XGBoost 82% of importance on features the loop can observe live (`query_frequency`, write rates, `index_exists`, EXPLAIN).
- **One design requirement surfaced:** XGBoost's KEEP/DROP accuracy on *present* indexes drops 11 points (0.866→0.755) if `index_scans_observed` / `index_size_bytes` are stale/zero; RF is unaffected (even improves). **The loop MUST refresh usage stats (warm the index) before re-evaluating a present index.** `features.py::extract(..., warm_usage=True)` already does exactly this (dedicated connection, close-before-read stale-snapshot handling from Week 2). Use it; do not read cold stats for present candidates.

Expectation set by this: **RF is the more robust controller**; XGBoost works but is sensitive to stats freshness. Report both.

---

## What this is / is NOT (so scope stays honest)

- **IS:** a controller that, each window, (re)computes live features from the running DB, asks a trained model per candidate for an action, applies it, and re-evaluates next window as the workload changes — scored on **cumulative cost over the whole timeline, including index-change (churn) cost**.
- **IS NOT:** a new sequential/RL model, anticipatory decisions, or multi-index interaction optimization. The model is the same static RF/XGBoost; it only ever sees the current window. Those are "Tier 2" and explicitly out of scope (documented limitation).

---

## Shared foundations already in place (reuse, do not rebuild)

- **Live feature extraction:** `src/advisor/features.py::extract(workload, mix, candidate, cfg, warm_usage=..., ...)` reads `pg_stat_*` + EXPLAIN + catalog from the running DB and returns a `CandidateFeatures`. This is the per-window snapshot source. **Use `warm_usage=True` for present candidates** (pre-flight requirement).
- **Trained models (reuse, no retrain):** `src/advisor/models.py` — train once on `split==train` (as Week 4) at loop start, then call `predict`/`predict_proba` (legal-masked) each window. `make_random_forest`, `make_xgboost`, `to_dataset`, `split_frames`, `apply_mask`.
- **Index DDL + build timing:** `src/advisor/labeler.py` — `create_index_timed(conn, candidate)` (returns build seconds), `drop_index`, `index_size_bytes`, `index_exists`. The build time is the **churn cost** the trajectory metric must charge.
- **Measurement protocol:** `src/advisor/replay.py::measure(workload, mix, cfg, repeats=..., queries_per_pass=..., seed=...)` → `ReplayResult` (read/write medians + IQR spread). One `measure(...)` call = one window's measured cost.
- **Cost objective:** `src/advisor/cost.py::CostModel.load().score(CostComponents(...))` — includes `index_build_time` as a component already, so churn is natively scoreable. Bounds calibrated to scales 0.1/0.3 — **do not change scales.**
- **Two mixes for drift:** `config/workload.yaml` defines `baseline` (~80/20 read/write) and `shifted` (different balance). The timeline sequences these (Task 1).
- **Per-scenario DB setup:** `scripts/generate_labels.py::_seed_scenario_db` / `_set_start_state` — reuse to build the initial DB.

---

## Problem statement

Build a closed-loop controller that runs a **time-varying** workload against a live Postgres, each window recomputes live features and asks a trained model (RF / XGBoost) whether to CREATE/KEEP/DROP/NO-OP each candidate index, applies those actions, and accumulates the measured cost (reads + writes + storage + **index build/churn**) across the whole timeline — so an **adaptive** advisor can be compared, on real measured cost, against **static** reference policies (never-index, always-index, and the rule-based decision held fixed), demonstrating that the tractable models adapt usefully to workload drift.

## Goals

A time-varying workload driver (Task 1); an agent loop that reuses live features + trained models + index DDL (Task 2); a trajectory cost metric that charges for index churn and resists thrashing via hysteresis (Task 3); an experiment runner that scores adaptive RF / adaptive XGBoost against static references over the same timeline and writes `docs/week6_1-results.json` + `docs/week6_1-findings.md` (Task 4); a fenced optional industry baseline (Task 5, LAST, after everything else).

---

## Tasks

### Task 1 — Time-varying workload driver (the thing to adapt to)

- **Objective:** A workload *timeline* with a regime change, so adaptivity is observable. Without drift, a static policy scores identically and there is nothing to show.
- **Implementation guidance:**
  - Define a timeline as an ordered list of `(mix_name, n_windows)` segments, e.g. `baseline×3 → shifted×3 → baseline×2`. Keep it config-driven (`config/timeline.yaml` or a CLI arg) so the demo can vary it.
  - Each **window** = one `measure(...)` worth of workload at the current segment's mix. Reuse the existing mixes; do not invent new SQL.
  - Deterministic: fixed master seed; per-window seeds derived from it so a run is reproducible.
- **Test requirements:** unit-test that the timeline expands to the right sequence of mixes and that window seeds are deterministic (no DB).
- **Demo:** print the expanded timeline (window index → mix) before a run.

### Task 2 — The agent loop (`src/advisor/agent.py`)

- **Objective:** One controller that, per window, snapshots → decides → applies → measures, reusing existing pieces.
- **Implementation guidance:**
  - `AdaptiveAgent(model, candidates, cfg, policy)` with `step(window) -> WindowRecord`. Per window:
    1. For each candidate, `extract(..., warm_usage=<candidate currently present>)` → `CandidateFeatures`. **Present candidates MUST warm** (pre-flight requirement) so KEEP/DROP stats are fresh.
    2. Build the feature row (same 11 columns as Week 4), `model.predict(..., index_exists=...)` with legal masking → action per candidate.
    3. Apply via the hysteresis policy (Task 3): maybe CREATE (`create_index_timed`, record build seconds) / DROP (`drop_index`) / else leave.
    4. `measure(workload, current_mix, cfg, ...)` the window → `ReplayResult`; record read/write medians + spread, current index set, any build cost incurred this window.
  - A **static baseline agent** shares the same loop but a fixed policy: `never_index` (all absent), `always_index` (all present), and `static_rule_based` (decide once at window 0 from the rule-based advisor, then hold). Same loop ⇒ same measurement ⇒ fair comparison.
  - Keep the model decision pure/injectable so adaptive-RF, adaptive-XGB, and the static policies are just different `policy`/`model` args.
- **Test requirements:** a `@pytest.mark.db` integration test on a tiny timeline (2 windows, 1–2 candidates) asserting a well-formed `WindowRecord` per window and that present candidates were warmed. Pure-logic: the decide→apply mapping (action → DDL call) unit-tested with a fake connection.
- **Demo:** run 4 windows, print per-window: mix, decided actions, index set, measured read/write.

### Task 3 — Trajectory cost + anti-thrash (the metric that makes it fair)

- **Objective:** Cumulative cost over the timeline that **charges for index churn** and a policy that **doesn't flip-flop on noise** (Week-3 finding: most decisions are near-ties within measurement spread — a naive argmax loop will thrash).
- **Implementation guidance:**
  - **Trajectory cost** = Σ over windows of the window's cost score, where each window's `CostComponents` uses that window's measured read/write, the current index storage, **plus any `index_build_time` paid that window** (a CREATE this window adds its build seconds; a DROP-then-later-CREATE pays twice — this is the whole point of charging churn). Reuse `CostModel`.
  - Also keep the **raw component totals** (read, write, storage, build) across the trajectory so a reads-faster/writes-slower/churn-heavy trade is visible, never hidden behind the scalar (spec requirement, `cost.py::breakdown()`).
  - **Hysteresis policy:** only *change* an index (CREATE or DROP) if the model recommends the change for **K consecutive windows** (K configurable, default 2), AND optionally only if the model's masked probability for the change exceeds a margin. This directly targets near-tie thrash. NO-OP/KEEP (no state change) apply immediately. Document K and the margin.
  - Record a **churn count** (number of CREATE+DROP actions actually applied) per policy — a headline stability number alongside cost.
- **Test requirements:** unit-test (no DB) on a synthetic window-cost sequence: churn is charged when the index set changes; hysteresis suppresses a single-window flip but allows a persistent one; churn count matches applied changes.
- **Demo:** print trajectory cost + churn count for adaptive vs static on the same timeline.

### Task 4 — Experiment runner + findings (`scripts/run_adaptive.py`)

- **Objective:** Run every policy over the **same** timeline on the same seeded DB and tabulate trajectory cost, raw components, and churn; write the artifact + findings. **No paper/report (deferred).**
- **Implementation guidance:**
  - Seed the DB once (`_seed_scenario_db` at a fixed scale/seed), snapshot/restore or re-seed between policies so each policy starts from the same state (re-seed is simplest and already supported via `create_test_db(drop_existing=True)`).
  - Policies: `adaptive_rf`, `adaptive_xgboost`, `static_never_index`, `static_always_index`, `static_rule_based`. (Laya is NOT run here — it's not competitive and needs a GPU; note it in findings, don't execute it.)
  - Write `docs/week6_1-results.json` in the Week-4/5 JSON shape: per policy `{ trajectory_cost, raw_components_total, churn_count, per_window: [...] }` + run metadata (timeline, K, margin, repeats, scale, cost weights).
  - `docs/week6_1-findings.md` (findings only): the trajectory-cost table (policy → cost, Δ vs never-index, Δ vs always-index, churn count), the per-component breakdown, a per-window cost curve description showing adaptive policies reacting *after* the mix flips (the visible "adaptivity"), and an honest verdict: do the adaptive models beat the static references on measured cost, and at what churn cost. **State the Tier-1 limitation plainly** (reactive not anticipatory; lag of up to K windows after drift; per-candidate independent, no index interactions).
  - Update `docs/HANDOFF.md`: add Week 6.1 after Week 6, mark done, set the report as the remaining deferred deliverable, bump test count, add `agent.py` / `run_adaptive.py` / `preflight_adaptive.py` to the file map, add the 6.1 results table.
- **Test requirements:** guarded smoke test of `run_adaptive.py --limit` on a 2-window timeline asserting a well-formed results dict with all policies present.
- **Demo:** the trajectory-cost table + churn counts + the updated HANDOFF.

### Task 5 — (FENCED, OPTIONAL, LAST) Industry baseline via HypoPG / Dexter

- **Do this only after Tasks 1–4 AND the static Week 6 are complete.** It is a stretch goal and must not block the core deliverable.
- **Reality check (important):** **PostgreSQL has NO built-in index advisor.** There is no setting to flip. The real comparators are third-party: **HypoPG** (hypothetical indexes + planner what-if; not an advisor by itself) and **Dexter** (an actual advisor built on HypoPG). "Compare to Postgres's own advisor" as originally phrased is not a thing; this task substitutes the honest equivalent.
- **Objective:** Add a `hypopg`/Dexter-driven policy as one more column in the same trajectory-cost table, so the adaptive ML policies have an external, non-ML reference beyond never/always/rule-based.
- **Implementation guidance (if attempted):**
  - Install the `hypopg` extension in the Docker image (`CREATE EXTENSION hypopg`); or run Dexter (Ruby gem) against the DB. Document whichever is used and pin versions.
  - Wrap it as another `policy` in the Task-2 loop: each window, ask HypoPG/Dexter for its recommended index set from the current workload, apply, measure, charge churn — identical scoring to the ML policies.
  - If integration proves painful, **stop and report it as attempted-not-completed** — the core result (adaptive ML vs static references) stands without it.
- **Test requirements:** guarded (`@pytest.mark.db` + skip if `hypopg` absent).
- **Demo:** the trajectory-cost table with the HypoPG/Dexter column added.

---

## Environment & setup (this laptop — same as Week 6)

```bash
pip install -e .[dev]            # no laya/GPU needed
# live Postgres (Docker available here):
docker run -d --name pg -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 postgres:16 -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
copy .env.example .env ; $env:INDEX_ADVISOR_DB = "week61"   # PowerShell

ruff check . ; pytest            # DB tests run with the server up
python scripts/preflight_adaptive.py                       # re-confirm the gate (no DB)
python scripts/run_adaptive.py --limit 2                   # sanity: tiny timeline
python scripts/run_adaptive.py --json docs/week6_1-results.json   # full run
```

**Do not** retrain or redesign the models (pre-flight says reuse works). **Do not** change scenario scales (cost bounds calibrated to 0.1/0.3). **Do not** skip warming present candidates (XGBoost KEEP/DROP depends on fresh stats). **Do not** write the paper/demo (deferred). **Do not** start Task 5 until the core + static Week 6 are done.

---

## Risks & gotchas (pre-flight-informed)

- **Stats freshness (XGBoost).** Covered: warm present candidates via `extract(warm_usage=True)`. If adaptive-XGBoost underperforms adaptive-RF, suspect stale stats first.
- **Thrashing on near-ties.** Week-3 showed most decisions are near-ties within noise; without hysteresis the loop flip-flops and looks worse than static. Task 3's K-consecutive rule + churn charge is the mitigation and a reportable finding in itself.
- **Fair starting state.** Re-seed the DB between policies so each starts identical; a policy inheriting another's indexes would bias the comparison.
- **Long DB run.** Each window is a `measure(...)`; a timeline × several policies is many measurements. Checkpoint per-window to the results file; honor the no-system-sleep gotcha (HANDOFF).
- **Comparability.** Use the same `repeats`/`queries_per_pass`/scale throughout; record them in the JSON.
- **No built-in Postgres advisor.** Task 5 uses HypoPG/Dexter; don't promise a "native Postgres advisor" number that cannot exist.
- **Scope honesty.** This is reactive Tier-1 adaptivity, not RL. Say so. The win claimed is "adaptive ML beats static references on measured cost under drift," not "learns an optimal policy."

## Definition of done

- Live Postgres reachable; `pytest -m db` runs.
- `src/advisor/agent.py` + `scripts/run_adaptive.py` committed; a time-varying timeline, the closed loop (live features + reused trained models + index DDL), trajectory cost charging churn, and hysteresis all implemented; present candidates warmed.
- `docs/week6_1-results.json` + `docs/week6_1-findings.md`: trajectory-cost table for adaptive_rf / adaptive_xgboost / static_never / static_always / static_rule_based, with raw-component breakdown, churn counts, and a verdict on whether adaptive ML beats the static references under drift — plus the explicit Tier-1 limitation.
- `docs/HANDOFF.md` updated: Week 6 done, Week 6.1 done (built on top, Week 6 not replaced), the report noted as the remaining deferred deliverable; file map + test count refreshed.
- `scripts/preflight_adaptive.py` kept as a regression check (or deleted — decide).
- **Out of scope / not done:** the paper report/demo; Tier-2 RL; Task 5 unless time remains after the static Week 6.
```

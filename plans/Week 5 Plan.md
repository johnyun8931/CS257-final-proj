# Week 5 Plan — Evaluate / Fine-tune Laya vs. the Classical Models

**Project:** Evaluating Jev-Like Decision Models for Adaptive Index Lifecycle Management (Jeff Huang, John Yun)

**Where this sits in the schedule:** Fifth of six weeks. Weeks 1–3 built the measurement pipeline and the labeled dataset; Week 4 trained the classical models and produced the first accuracy results. This week puts **Laya** next to them on the same held-out mix. Week 6 then does the end-to-end live-database outcome comparison + report/demo.

> **Pick-up note (read first).** This plan is written to be run on a **GPU machine** (the authors' second machine, or Colab / Kaggle free 2×T4). The primary dev machine has **no GPU**, `laya`/`torch`/`transformers` are **not installed** there, and nothing in this plan has been run yet. Everything below is verified against the repo as of the end of Week 4 (`main`, 111 tests, ruff clean) and against the **real** Laya package on PyPI (see "Laya reality check").

---

## Project context (recap)

The project tests whether the **Laya** typed decision model can make effective PostgreSQL index-lifecycle decisions (**CREATE / KEEP / DROP / NO-OP**) versus Random Forest, boosted-tree, and rule-based baselines, judged on **both** action-prediction accuracy (macro-F1, per-action precision/recall, calibration) and real database outcomes. This week covers only the **accuracy** dimension for Laya; the database-outcome comparison is Week 6.

**The bar to beat (Week 4, held-out `shifted` mix, macro-F1):**

| Method | macro-F1 | Calibration |
|--------|---------:|-------------|
| no-index baseline | 0.384 | — |
| rule-based baseline | 0.493 | — |
| Random Forest | **0.861 ± 0.002** | Brier 0.176, ECE 0.024 |
| XGBoost | **0.851 ± 0.002** | Brier 0.193, ECE 0.048 |

Full detail: `docs/week4-findings.md`, numbers in `docs/week4-results.json`. **Deliverable for Week 5:** Laya's macro-F1 / per-action P/R / calibration on the *same* held-out mix, placed in this table, with a stated verdict on whether Laya is competitive with the classical tabular models.

---

## Laya reality check (what actually ships — do not skip)

The handoff and Weeks 1–3 plans quote a `Router().predict(state, questions)` API with `questions` as a **list**. **The real PyPI package differs**, and the committed JSONL was written to the documented (list) shape. Reconcile both this week. Verified from PyPI (`laya` 0.1.0+, author "Convai Innovations", Apache-2.0):

- **It is the right model**: a non-autoregressive "System 1" typed decision engine with `choice` / `score` / `noul` primitives and calibrated probabilities, no text generation. Matches the project's "Jev-like typed decision model".
- **Install:** `pip install laya` pulls `torch>=2.0`, `transformers>=4.45`, `safetensors`, `huggingface_hub`, `numpy` — several GB. (The `pyproject.toml` extra pins `laya==0.1.0`; bump to a current version if needed and record which.)
- **Load + predict (the real API):**
  ```python
  import laya
  agent = laya.load("convaiinnovations/rl-agent")   # auto-downloads weights from HF Hub
  result = agent.predict(state, questions)           # state: str | dict ; questions: DICT keyed by name
  ans = result["answers"]["action"]
  ans["choice"]        # -> top label, e.g. "CREATE"
  ans["confidence"]    # -> calibrated confidence for the top label
  # per-option probabilities are also returned on the choice answer; confirm the
  # exact key on first run (e.g. ans["probabilities"] / ans["probs"]) and map
  # them into advisor.models.ACTIONS order for Brier/ECE.
  ```
- **Two concrete gaps to bridge (Task 1):**
  1. **questions shape.** Real API wants a **dict** `{"action": {"type": "choice", "instructions": ..., "criteria": {...}}}`. Our `data/decisions_v2.jsonl` stores `questions` as a **list** `[{"type": "choice", ...}]` (see `src/advisor/state.py::laya_question`). The adapter must convert list → dict (use the key `"action"`).
  2. **output → ACTIONS vector.** `advisor.metrics.evaluate(method, y_true, y_pred, proba)` expects `proba` as an `(n_rows, 4)` matrix in `advisor.models.ACTIONS` order `(CREATE, NO-OP, KEEP, DROP)`. Laya only returns probabilities over the **legal** options for that row (2 of 4). Fill the two illegal actions with 0.0 and place the legal ones in their ACTIONS slots — this is already exactly what `advisor.models.apply_mask` produces for the trees, so Laya is scored on the identical layout.
- **GPU vs CPU:** inference is one forward pass (~35 ms on GPU); CPU works but is slow. **Fine-tuning is GPU-only** (the plans always said Colab/Kaggle 2×T4). If this machine has no GPU, do Task 2 (zero-shot eval) and defer Task 3 (fine-tune) to a GPU runtime.
- **HF auth:** weights download from `convaiinnovations/rl-agent`. If the Hub asks for auth, set `HF_TOKEN` in the environment (never commit it; add it to `.env.example` as a documented, optional var).

---

## Shared foundations already in place (reuse, do not rebuild)

- **Dataset (committed):** `data/decisions_v2.jsonl` — 864 lines, one per (scenario, candidate), each with `state` (JSON string of the 11 decision-state features + identifiers), `questions` (list with one `choice`), `split` ("train"=`baseline` mix / "test"=`shifted` mix), and **either** `expected` (confident hard label) **or** `gold` (teacher probabilities over the legal actions). `data/decisions_v2.csv` carries the same rows + `reference_action` + `confidence` in the same order.
- **Metrics (reuse verbatim):** `src/advisor/metrics.py::evaluate(method, y_true, y_pred, proba=None)` returns an `Evaluation` (macro-F1, per-action P/R/F1, Brier, ECE, confusion). `y_true`/`y_pred` are action strings; `proba` is the `(n, 4)` ACTIONS-ordered matrix. Macro-F1 averages over all four actions (spec wording). Use it so Laya's numbers are computed identically to the trees'.
- **Action constants + masking:** `src/advisor/models.py` — `ACTIONS`, `apply_mask`, `legal_mask`, `decode_labels`. The Laya adapter should produce the same `(n,4)` legal-masked `proba` these helpers define.
- **Decision-state / Laya payload builder:** `src/advisor/state.py` — `build_state`, `laya_payload`, `laya_question`. The JSONL was generated from these; the adapter can either consume the committed JSONL directly or rebuild payloads from `state.py` (prefer consuming the JSONL so there is no drift from what is committed).
- **Reporting precedent:** `scripts/train_classical.py` + `docs/week4-findings.md` + `docs/week4-results.json`. Match this shape for Week 5 so the two sit side by side.

---

## Problem statement

Stand up Laya against the Week-4 bar on the **same** held-out `shifted` mix, scored with the **same** metrics, despite (a) the real Laya API differing from the documented one, (b) Laya returning probabilities only over legal actions, and (c) fine-tuning needing a GPU. Produce a zero-shot number first (always runnable), then a fine-tuned number if a GPU is available, and report a clear competitive verdict.

> **Primary path for this week = "evaluate base Laya" (zero-shot).** Task 2 is the headline deliverable: load the published `convaiinnovations/rl-agent` checkpoint and score it as-is on the held-out mix. Fine-tuning (Task 3) is the conditional, GPU-only follow-on — do it only if zero-shot is not already clearly competitive. The accuracy number the project needs can come from the zero-shot run alone.

## Goals

A `src/advisor/laya_model.py` adapter wrapping `laya.load(...).predict(...)` into the same predict/predict-proba shape the trees expose; a `scripts/evaluate_laya.py` that evaluates on the held-out test split and writes `docs/week5-results.json`; an optional LoRA/`laya-train` fine-tune on the train split with the fine-tuned model re-evaluated on the same held-out split; `tests/test_laya_model.py` with Laya-dependent tests **guarded** so the suite stays green when `laya`/weights are absent (same pattern as the DB tests skipping without Postgres); and `docs/week5-findings.md` placing Laya next to RF/XGBoost with a verdict.

---

## Tasks

### Task 1 — Laya adapter (`src/advisor/laya_model.py`)

- **Objective:** One class, `LayaAdvisor`, that turns a committed JSONL row into a legal, ACTIONS-ordered prediction + probability vector, hiding the real-API quirks in "Laya reality check".
- **Implementation guidance:**
  - `LayaAdvisor.load(model_id="convaiinnovations/rl-agent")` wraps `laya.load(...)`. Keep the model handle private; expose `predict_row(row) -> (action_str, proba_vec)` and batch helpers `predict(rows)` / `predict_proba(rows)`.
  - For each JSONL row: parse `state` (pass the JSON string straight through, Laya accepts str or dict), convert the `questions` **list** to the **dict** shape `{"action": <the one choice question>}`, call `agent.predict(state, questions)`, read `result["answers"]["action"]`.
  - Map the returned top label to the action string; map per-option probabilities into an `(4,)` vector in `ACTIONS` order with illegal actions = 0.0 (reuse `advisor.models.ACTIONS`; the result equals a one-row `apply_mask` output). If Laya's probability key name is unknown until runtime, resolve it once in a small `_extract_proba(answer)` helper and assert the legal options are present.
  - Deterministic eval: set eval mode / disable dropout; record the resolved `laya.__version__` and `model_id` in the results JSON for reproducibility.
- **Test requirements (`tests/test_laya_model.py`, all guarded):** gate the module-import + model-load tests behind `importlib.util.find_spec("laya")` with `pytest.mark.skipif(... , reason="laya not installed")`, mirroring how DB tests skip without Postgres. Add **unguarded** pure-logic tests that need no model: list→dict question conversion, `_extract_proba` → ACTIONS-ordered vector with illegal slots zeroed and legal slots summing to 1, and label-string mapping. These run everywhere and keep CI meaningful without the heavy dep.
- **Demo:** load the model, print one row's `state`, the legal actions, Laya's chosen action + confidence, and the 4-vector.

### Task 2 — Zero-shot evaluation on the held-out mix (`scripts/evaluate_laya.py`)

- **Objective:** The headline Week-5 number: base (un-fine-tuned) Laya's macro-F1 on the `shifted` holdout, next to RF/XGBoost.
- **Implementation guidance:**
  - Read `data/decisions_v2.jsonl`; filter to `split == "test"` (this is the same held-out `shifted` mix the trees were tested on). Derive `y_true` per row from `expected` (hard label) or the argmax of `gold` (near-tie) — i.e. the same reference action the CSV's `reference_action` holds; cross-check against `data/decisions_v2.csv` row order to be safe.
  - Run `LayaAdvisor` over the test rows → `y_pred`, `proba (n,4)`.
  - Score with `advisor.metrics.evaluate("laya_zeroshot", y_true, y_pred, proba)`.
  - Write `docs/week5-results.json` in the **same structure** as `docs/week4-results.json` (method → macro_f1, accuracy, brier, ece, per_action, confusion) and print a summary like `train_classical.py` does, including the Week-4 rows for a side-by-side table.
  - Note the modest-dataset caveat: a single zero-shot pass has no seed variance, so report it as a point estimate and say so.
- **Test requirements:** a guarded smoke test that runs the script on a tiny slice (e.g. `--limit 8`) and asserts a well-formed results dict with all four actions in the confusion matrix labels. Add `--limit` for exactly this.
- **Demo:** `python scripts/evaluate_laya.py --limit 8` on CPU (sanity), then the full `python scripts/evaluate_laya.py` on GPU.

### Task 3 — Fine-tune Laya (LoRA) — GPU only, optional

- **Objective:** Find out whether fine-tuning on the train split closes any zero-shot gap to the trees. The plan has always flagged this as "try LoRA only if useful or needed", and the dataset is modest (~351 effective confidence-weighted samples), so this is **conditional**: only do it if zero-shot is not already clearly competitive, and only on a GPU.
- **Implementation guidance:**
  - Train on `split == "train"` **only** (the `baseline` mix) — never touch the `shifted` test rows, same holdout discipline as Week 4.
  - Feed Laya's `laya-train` from `data/decisions_v2.jsonl`: `expected` lines are hard labels, `gold` lines are teacher probabilities (both already emitted — do not regenerate). Confirm the exact `laya-train` entry point / signature from the installed package (`python -c "import laya, inspect; print([n for n in dir(laya)])"`) and pin it in this file once known.
  - Fit calibration temperatures on a held-out slice of **train** (not the test mix). Use LoRA to keep it feasible on 2×T4.
  - Re-run Task 2's evaluation with the fine-tuned checkpoint → `"laya_finetuned"` row in the same results JSON.
  - Push the checkpoint to HF Hub (per Week-1 plan) with `HF_TOKEN` from env; record the repo id in the findings. Never commit weights or tokens.
- **Test requirements:** none that require a GPU in CI. If any fine-tune helper is pure-Python (e.g. building the train/val split from the JSONL), unit-test that part guarded-free.
- **Demo:** show train/val sizes, a few training-loss points, and the fine-tuned eval row beside zero-shot and the trees.

### Task 4 — Findings + handoff update

- **Objective:** Close Week 5 with a reproducible write-up and a correct handoff so Week 6 can start cold.
- **Implementation guidance:**
  - `docs/week5-findings.md` in the `week4-findings.md` shape: what was built, the real-API decisions from "Laya reality check", the results table (no-index / rule-based / RF / XGBoost / laya_zeroshot / laya_finetuned?), per-action detail, calibration, and a plain **verdict** ("Laya is / is not competitive with the classical tabular models on action accuracy, by X macro-F1"). State honestly if only zero-shot ran (no GPU here) and what remains for the GPU run.
  - Record exact repro: `laya` version used, `model_id`, GPU, commands.
  - Update `docs/HANDOFF.md`: mark Week 5 done (or "zero-shot done, fine-tune pending GPU"), set Week 6 NEXT, bump the test count, add `laya_model`, `evaluate_laya` to the file map, and add the Week-5 results table next to Week-4's.
- **Demo:** the rendered findings + the updated handoff table.

---

## Environment & setup (GPU machine)

```bash
# from repo root (index-advisor/)
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\Activate.ps1
pip install -e .[dev,laya]                         # dev + the laya extra (torch/transformers, several GB)
# if the HF weights need auth:
#   setx HF_TOKEN "..."   (Windows)   /   export HF_TOKEN=...   (bash)   -- never commit it

ruff check . && pytest                             # laya + DB tests skip when unavailable

python scripts/evaluate_laya.py --limit 8          # CPU sanity first
python scripts/evaluate_laya.py --json docs/week5-results.json    # full zero-shot (GPU)
# Task 3 (GPU, optional): fine-tune, then re-run evaluate_laya with the checkpoint
```

**Do not** random-split or re-generate the dataset. Use the committed `split` column exactly as Week 4 did. **Do not** evaluate on the train/`baseline` mix — the held-out number is the `shifted` / `split==test` rows only.

---

## Risks & gotchas (pre-flight, so the GPU machine doesn't rediscover them)

- **API drift (documented vs. real).** Covered in "Laya reality check" — list→dict questions, `result["answers"][name]`, probabilities over legal options only. Resolve the exact probability key on first load and pin it in `laya_model.py`.
- **Probability key / shape unknown until runtime.** Isolate it in `_extract_proba`; fail loudly with the actual answer dict printed if the expected keys are missing.
- **Illegal-action mass.** Laya only scores legal options, so no masking is needed on its side — but still emit the `(n,4)` ACTIONS vector with zeros for illegal actions so Brier/ECE are computed on the same layout as the trees.
- **Pin mismatch.** `pyproject.toml` pins `laya==0.1.0`; if a newer version is required to load `convaiinnovations/rl-agent`, bump the pin and note the version in the findings + commit message.
- **Modest dataset.** ~351 effective samples; fine-tuning may overfit. Zero-shot is the robust baseline number; treat fine-tuning as the "only if it helps" path and report either outcome honestly.
- **Keep the suite green without the dep.** Guard every Laya/model-load test with `skipif(find_spec("laya") is None)`; keep the adapter's pure logic (conversion, proba mapping) unit-tested unguarded so CPU/CI still exercises it.

## Definition of done

- `src/advisor/laya_model.py` + `scripts/evaluate_laya.py` + `tests/test_laya_model.py` committed; ruff clean; full suite green with Laya tests skipping when the dep is absent and the pure-logic tests passing everywhere.
- `docs/week5-results.json` contains at least the `laya_zeroshot` row (and `laya_finetuned` if a GPU run was done), in the Week-4 JSON structure.
- `docs/week5-findings.md` places Laya next to RF/XGBoost with a stated competitive verdict and honest scope (what ran, what is GPU-deferred).
- `docs/HANDOFF.md` updated: Week 5 status, Week 6 set as NEXT, file map + test count refreshed.

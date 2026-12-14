# Presentation — 15-Slide Version

**Project:** Learned vs. Heuristic Index-Lifecycle Advisors for PostgreSQL
**Author:** John Yun — CS257 Database Systems

> Tightened to 15 slides for a ~15-minute talk. Bullets = on the slide;
> *Speaker note:* = say it, don't print it. `[IMAGE: file.png]` = figure from
> `presentation/images/`.

---

## Slide 1 — Title

- **Learned vs. Heuristic Index-Lifecycle Advisors for PostgreSQL**
- A measured-outcome comparison of tabular ML and a typed decision model
- John Yun — CS257 Database Systems

*Speaker note:* Hook — "Which indexes should a database keep? I compared ML
advisors against a rule-of-thumb heuristic, judged on the real cost of the
database they produce."

---

## Slide 2 — The problem & why it's hard

- Secondary indexes are a **trade-off**: faster reads, but slower writes +
  storage + build cost
- Workloads change → the right index set is **not static**
- Per candidate column, decide: **CREATE / KEEP / DROP / NO-OP**
- **Hard because:** no universally right answer; benefit is often **tiny vs.
  noise**; optimizer estimates **≠ real runtime**

*Speaker note:* These three difficulties drive every design choice: declared
objective, measured labels, confidence on near-ties.

---

## Slide 3 — Background & where this fits

- Advisors decompose into: **candidate generation → selection → benefit
  estimation**; the research frontier is **benefit estimation**
- Two credible model families: classical **tabular ML** (RF, XGBoost) vs. newer
  **typed / LLM-style decision models**
- Literature caution: decision models are **high-variance** → must report
  **calibration**, not just accuracy

*Speaker note:* We test tabular vs. typed-model on a measured ruler, with
calibration as a first-class metric.

---

## Slide 4 — Research question & goal

- **Can a supervised decision model choose index-lifecycle actions as well as
  classical tabular models and a rule-based heuristic** — while keeping
  performance and index costs competitive?
- Judged on **TWO** criteria; "good" = wins/holds on **both**:
  1. **Action accuracy** — agreement with a measured reference policy
  2. **Real database outcome** — measured net cost of following the advice

*Speaker note:* Accuracy alone is not enough — that's the whole framing.

---

## Slide 5 — Setup & the shared ruler

- One **single-column** index at a time; absent → {CREATE, NO-OP},
  present → {KEEP, DROP}
- Schema: `customers` / `orders` / `order_items`; **6 candidate indexes**;
  two mixes (`baseline` read-heavy, `shifted` write-heavy) → **train on one, test
  on the other**
- **Declared cost objective** (lower better):
  `0.5·read + 0.3·write + 0.1·storage + 0.1·build`
  - Scores labels, baselines, and models **identically**; raw components always
    reported

*Speaker note:* The declared objective is what makes the comparison fair and
apples-to-apples.

---

## Slide 6 — Dataset generation (A/B measurement)

`[IMAGE: sequence_label.png]`

- For each candidate, **measure** every action's outcome; lowest cost = the
  **reference label**
- Single-column → only 2 resulting states (PRESENT/ABSENT) → measure each once;
  **build timed outside** the window → shared overhead cancels (A/B)
- Label carries a **continuous confidence**; clear win → hard label, near-tie →
  soft label

*Speaker note:* Walk the diagram left to right: seed → set state → measure both →
pick cheaper.

---

## Slide 7 — Dataset: the key insight + numbers

- **Problem:** blended mix → one index touches ~10% of workload → benefit buried
  in noise → coin-flip labels. "Measure harder" **didn't** help; **workload
  focus** did
- **Fix:** 3 **archetypes** per candidate (`blended`, `focused_read`,
  `write_indexed`) → ≈ doubled confidence
- **864 decisions** (144 scenarios × 6); **304 confident**; split **432 train /
  432 test** by mix (never random)

*Speaker note:* Fixing the label *signal*, not the model, was the hardest part.

---

## Slide 8 — Features & shared state

- **11 features/candidate**, live from DB + workload:
  - workload rates incl. **`column_write_rate`** (do writes hit the *indexed*
    column?)
  - optimizer `EXPLAIN` estimates — **features only, never the label**
  - catalog/usage: `index_exists`, scans, size
- **One canonical state → two drift-free views** (tabular row + typed question) →
  both model families see identical info

*Speaker note:* `column_write_rate` is decisive for NO-OP/DROP; EXPLAIN is input,
not truth.

---

## Slide 9 — Architecture

`[IMAGE: deployment.png]`

- **CPU workstation:** toolkit (extraction, replay, cost model, labeler, models,
  comparator) + committed dataset
- **Dockerized PostgreSQL 16** (`pg_stat_statements`, `autovacuum=off`) =
  disposable measured DB
- **Optional GPU host:** typed model, reads committed dataset view — no coupling
  across the measurement boundary

*Speaker note:* (Optionally mention `usecase.png`/`activity.png` exist as backups.)
DB is isolated and disposable.

---

## Slide 10 — Methods compared

- **No-Index** (lower bound) and **Rule-based heuristic** (the bar):
  thresholds on frequency / selectivity / write-rate; KEEP if scanned, else DROP
  - Chosen as the bar: **interpretable, same inputs, tunable** (not a straw man)
- **Random Forest** (400 trees) and **XGBoost** (300 trees, depth 4, lr 0.05)
- **Typed decision model (Laya):** one-pass, calibrated probabilities, no text
  generation
- All answer the **same legal question** over the **same state**

*Speaker note:* A what-if selector would judge against optimizer *estimates* —
we deliberately use the measured ruler.

---

## Slide 11 — Training & evaluation setup

- Train on baseline mix only; **test on held-out shifted mix** (generalization
  across regime)
- Explicit choices: 11 features (**exclude archetype** → would leak the label
  regime); **legal-action masking**; **confidence-weighted** training
- Laya fine-tune: hard labels (confident) + soft labels (near-ties); calibration
  temps on a train slice
- Report **variance:** 5-fold CV + 5 seeds; metrics: macro-F1, per-action P/R,
  calibration (Brier, ECE), and **measured net cost**

`[IMAGE: variance.png]`

*Speaker note:* CV (circles) and held-out (crosses) agree → not overfitting.

---

## Slide 12 — Results: action accuracy

`[IMAGE: accuracy_macrof1.png]`

| Method | macro-F1 | ECE |
|--------|---------:|----:|
| No-index | 0.384 | — |
| Rule-based | 0.493 | — |
| **Random Forest** | **0.861** | 0.024 |
| **XGBoost** | **0.851** | 0.048 |
| Laya (zero-shot) | 0.345 | 0.141 |
| Laya (fine-tuned) | 0.466 | 0.063 |

- Tree models **beat the rule-based bar by ~0.36**, well-calibrated, no action
  collapses

*Speaker note:* Rule-based is brittle under write drift (almost never a correct
DROP); `confusion.png` is a backup slide if asked.

---

## Slide 13 — Results: typed model under hardware limits

`[IMAGE: laya_improvement.png]`

- **Constraint:** single 8 GB GPU → full fine-tune OOM'd → **head-only** on ~390
  items
- Fine-tune gains, right direction: macro-F1 **0.345 → 0.466**, ECE **0.141 →
  0.063**, collapse → **all four actions**
- **Verdict:** learns the policy's *structure*, but not competitive with trees at
  this data/compute scale (ceiling **not** claimed reached)

*Speaker note:* Limitation-with-a-silver-lining; honest about what more hardware
could show.

---

## Slide 14 — Results: measured cost + both dimensions

`[IMAGE: two_dimensions.png]`

| Method | net cost | read (s) | storage (MB) | build (s) |
|--------|---------:|---------:|-------------:|----------:|
| No-index | 0.1540 | 271.2 | 0 | 0.0 |
| Rule-based | 0.1217 | 140.0 | 1083 | 18.0 |
| **Random Forest** | **0.1126** | 153.9 | 598 | 10.5 |
| **XGBoost** | **0.1123** | 152.7 | 568 | 8.4 |

- Tree models **beat both baselines on measured cost too** → win **both**
  dimensions
- Small scalar gap (~0.009) but ≈ **half the index storage & build cost** —
  scalar understates it (read weighted 0.5)

*Speaker note:* `netcost.png` is the backup if you want the raw-component bars.
This is the key takeaway slide.

---

## Slide 15 — Conclusions, challenges & future work

- **Classical tabular models win both dimensions** — accuracy and measured cost;
  typed model credible but not yet competitive
- **Lessons:** (1) the **label signal** was the hard part; (2) **report raw
  components**; (3) **measure outcomes, not estimates**
- **Challenges:** noisy near-ties (→ archetypes), GPU memory (→ head-only),
  measurement discipline (build outside window)
- **Future:** index **interactions**; a **closed-loop** controller that adapts as
  the workload drifts
- **References:** Breaking-It-Down (VLDB), RIB (SIGMOD), LIB, Beauty, Refactoring,
  IA2 / AutoIndexer, LLMIA, NeurBench, LLM-vs-DTA — full list in the report

*Speaker note:* Close on the one-liner: "ML advisors beat the heuristic on both
accuracy and real database cost."

---

## Image reference (files in `presentation/images/`)

| File | Slide |
|------|-------|
| `sequence_label.png` | 6 — A/B labeling |
| `deployment.png` | 9 — architecture |
| `variance.png` | 11 — eval setup |
| `accuracy_macrof1.png` | 12 — accuracy |
| `laya_improvement.png` | 13 — typed model |
| `two_dimensions.png` | 14 — both dimensions |

**Backups (not on a slide, use if asked):** `usecase.png`, `activity.png`,
`class.png`, `sequence_compare.png`, `confusion.png`, `netcost.png`.

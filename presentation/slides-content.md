# Presentation — Slide Content

**Project:** Learned vs. Heuristic Index-Lifecycle Advisors for PostgreSQL
**Author:** John Yun — CS257 Database Systems

> Slide-by-slide content. Bullets are what goes on the slide; *Speaker note:*
> lines are what to say but not print. `[IMAGE: file.png]` marks which figure
> from `presentation/images/` to drop on that slide.

---

## Slide 1 — Title

- **Learned vs. Heuristic Index-Lifecycle Advisors for PostgreSQL**
- A measured-outcome comparison of tabular models and a typed decision model
- John Yun — CS257 Database Systems

*Speaker note:* One-line hook — "Which indexes should a database keep? I compared
machine-learning advisors against a rule-of-thumb heuristic, judged on the real
cost of the database they produce."

---

## Slide 2 — Introduction: the problem

- Secondary indexes are a **trade-off**, not a free win:
  - Speed up selective **reads**
  - Slow down **writes** to the indexed column
  - Cost **storage** and a one-time **build**
- Workloads change over time → the right index set is **not static**
- Per candidate column, a DBA must repeatedly decide:
  **CREATE / KEEP / DROP / NO-OP**

*Speaker note:* This is the everyday "auto-admin" question. Set up that it's a
decision problem, one index at a time.

---

## Slide 3 — Why it's hard

- **No universally correct answer** — depends on what you optimize (reads vs.
  writes vs. storage)
- **Benefit is often tiny vs. measurement noise** → naive "best action" labels
  are unreliable
- **Optimizer estimates ≠ real runtime** → a credible method must *measure*, not
  guess

*Speaker note:* These three difficulties motivate every design choice later:
declared objective, measured labels, confidence on near-ties.

---

## Slide 4 — Background: index advisors

- Modern advisors decompose into three blocks:
  **candidate generation → index selection → benefit estimation**
- The active research frontier is **benefit estimation** (learned / measured,
  moving away from raw optimizer what-if)
- Two credible model directions in the literature:
  - Classical **tabular ML** (random forest, gradient-boosted trees)
  - **Typed / LLM-style decision models** (newer, higher-variance)
- Known caution: decision models show **high variance** → must report
  **calibration**, not just average accuracy

*Speaker note:* Positions the project in the field. We test the tabular vs.
typed-model comparison on a measured ruler.

---

## Slide 5 — Research question & goal

- **Research question:** Can a supervised decision model choose useful
  single-column index-lifecycle actions **as well as** classical tabular models
  and a rule-based heuristic, while keeping query performance and index costs
  competitive?
- **Judged on TWO independent criteria:**
  1. **Action accuracy** — agreement with a measured reference policy
  2. **Real database outcome** — measured net cost of following the advice
- A method is "good" only if it wins/holds on **both**

*Speaker note:* Emphasize the two-dimensional bar — accuracy alone is not enough.

---

## Slide 6 — Scope & setup

- One candidate **single-column B-tree index** at a time
- State-conditioned actions: absent → {CREATE, NO-OP}; present → {KEEP, DROP}
- **Schema:** bounded order-processing DB — `customers`, `orders`,
  `order_items` (laptop-scale)
- **6 candidate indexes** justified by WHERE / JOIN / GROUP BY / ORDER BY clauses
- **Two workload mixes:** `baseline` (~80% read) and `shifted` (more writes) →
  train on one, test on the other

*Speaker note:* Keeps the action space tractable and all four actions reachable.

---

## Slide 7 — The declared cost objective (the shared ruler)

- One scalar, **lower is better**:
  `score = 0.5·read + 0.3·write + 0.1·storage + 0.1·build`
  (each component min–max normalized)
- A **declared value judgment**, not objective truth — stated up front,
  inspectable
- Same objective scores the **labels, the baselines, and the models** → fair,
  comparative
- **Every raw component also reported** → trade-offs never hidden behind the
  scalar

*Speaker note:* This is what makes the whole comparison apples-to-apples.

---

## Slide 8 — Dataset generation: differential A/B measurement

- For each candidate, **measure** the outcome of every allowed action; the
  lowest-cost action = the **reference label**
- Single-column index → only **two resulting states**: PRESENT vs ABSENT →
  measure each once
- Index **build time measured OUTSIDE** the read/write window (no contamination)
- Same workload on cloned states differing only in the index → **shared
  overhead cancels** (A/B)

`[IMAGE: sequence_label.png]`

*Speaker note:* Walk the diagram: seed → set state → measure PRESENT → measure
ABSENT → pick the cheaper one.

---

## Slide 9 — Dataset generation: confidence & archetypes

- Label carries a **continuous confidence** = gap / (gap + measurement spread)
  - Clear win → confident **hard** label; near-tie → **soft** distribution
- **Key finding:** under a blended mix, one index touches ~10% of the workload →
  effect buried in noise → coin-flip labels
  - "Measure harder" **didn't** help; **workload focus** did
- → Three **archetypes** per candidate: `blended`, `focused_read`,
  `write_indexed` (≈ doubled label confidence)

*Speaker note:* This was the hardest part — fixing the *signal*, not the model.

---

## Slide 10 — Dataset: the numbers

- **864 labeled decisions** (144 scenarios × 6 candidates)
- **304 confident** labels; confidence-weighted effective ≈ **351**
- All four actions represented: NO-OP 283, DROP 240, KEEP 192, CREATE 149
- **Split by workload mix:** 432 train (baseline) / 432 test (shifted) — never a
  random split

*Speaker note:* Modest but usable; the by-mix split is a genuine
generalization test.

---

## Slide 11 — Feature extraction

- **11 features per candidate**, collected live from the DB + workload:
  - Workload: `query_frequency`, `workload_write_rate`, **`column_write_rate`**
  - Optimizer estimates (features ONLY): `est_selectivity`, `est_cardinality`,
    `explain_startup/total_cost`, `explain_plan_rows`
  - Catalog/usage: `index_exists`, `index_scans_observed`, `index_size_bytes`
- **`column_write_rate`** added because total write rate can't tell whether
  writes hit the *indexed* column — decisive for NO-OP/DROP
- One **canonical state** → two drift-free views (tabular row + typed question)

*Speaker note:* EXPLAIN values are inputs, never the label — estimates ≠ runtime.

---

## Slide 12 — Architecture: system overview

`[IMAGE: usecase.png]`

- Operator drives: dataset generation, model training, typed-model evaluation,
  net-cost comparison
- PostgreSQL is the **measured environment**
- Dataset generation *includes* feature extraction + A/B outcome measurement

*Speaker note:* Use-case view — the "what the system does" slide.

---

## Slide 13 — Architecture: components & deployment

`[IMAGE: deployment.png]`

- **CPU workstation:** advisor toolkit (extraction, replay, cost model, labeler,
  tabular models, comparator) + committed dataset
- **Dockerized PostgreSQL 16** (`pg_stat_statements`, `autovacuum=off`) =
  disposable measured DB
- **Optional GPU host:** typed decision model — reads the committed dataset view,
  no coupling across the measurement boundary

*Speaker note:* Note the isolation: nothing production, DB is disposable.

---

## Slide 14 — Key component: per-candidate pipeline

`[IMAGE: activity.png]`

- Fix legal actions from index state → extract features →
  measure PRESENT & ABSENT (build outside window) →
  reference action = argmin → confident hard label OR soft near-tie label
- Emits both the **tabular** and **typed** views from one state object

*Speaker note:* This activity diagram is the per-decision "recipe."

---

## Slide 15 — The non-learned baselines (and why)

- **No-Index** — never maintain a candidate index (lower bound)
- **Rule-based heuristic** — transparent thresholds:
  - Absent → CREATE if frequent **and** selective **and** not write-heavy; else
    NO-OP
  - Present → KEEP if scanned ≥ once; else DROP
- **Why a threshold heuristic as the bar?**
  - Interpretable (mirrors real DBA rules of thumb)
  - Consumes the **same features** → isolates the decision function
  - Tunable → a genuine, improvable baseline

*Speaker note:* Defend the choice: a what-if selector would judge against
optimizer *estimates*, not the measured ruler we adopt.

---

## Slide 16 — ML architectures

- **Random Forest:** 400 trees, min-leaf 2, unrestricted depth,
  `balanced_subsample` class weighting
- **XGBoost:** 300 trees, depth 4, lr 0.05, subsample/colsample 0.9, L2 = 1.0,
  `multi:softprob`
- **Typed decision model (Laya):** non-autoregressive "System-1" model, one
  forward pass, calibrated per-option probabilities, no text generation
- All three answer the **same legal question** over the **same state**

*Speaker note:* Modest hyperparameters on purpose — small dataset.

---

## Slide 17 — Training setup

- Train on `split == train` (baseline mix) only; **never touch** the held-out
  shifted mix
- **Three explicit decisions:**
  1. Features = the 11 state fields (drop identifiers; **exclude archetype** —
     it would leak the label-generation regime)
  2. **Legal-action masking** at inference (zero illegal actions, renormalize)
  3. **Confidence-weighted training** (near-ties count less)
- **Laya fine-tune:** confident labels = hard targets, near-ties = soft teacher
  targets; calibration temps fit on a train slice

*Speaker note:* Masking makes every method answer the same question.

---

## Slide 18 — Testing / evaluation methodology

- Evaluate on the **held-out shifted mix** (generalization across regime)
- **Axis 1 — accuracy:** macro-F1 (primary), per-action precision/recall,
  calibration (Brier, ECE)
- **Axis 2 — measured outcome:** apply recommendations on live PostgreSQL,
  score **net cost**
- Report **variance:** 5-fold CV on train + 5 seeds on the holdout

`[IMAGE: variance.png]`

*Speaker note:* CV (circles) and held-out (crosses) agree → not overfitting.

---

## Slide 19 — Results: action accuracy

`[IMAGE: accuracy_macrof1.png]`

| Method | macro-F1 | ECE |
|--------|---------:|----:|
| No-index | 0.384 | — |
| Rule-based | 0.493 | — |
| **Random Forest** | **0.861** | 0.024 |
| **XGBoost** | **0.851** | 0.048 |
| Laya (zero-shot) | 0.345 | 0.141 |
| Laya (fine-tuned) | 0.466 | 0.063 |

- Both tree models **beat the rule-based bar by ~0.36** and are well-calibrated

*Speaker note:* Held-out matches train CV → the gain generalizes.

---

## Slide 20 — Results: per-action behavior

`[IMAGE: confusion.png]`

- Tree models: **no action collapses** (every action F1 ≥ 0.78)
- Rule-based nearly never issues a correct **DROP** on the shifted mix → brittle
  under write-heavy drift
- Zero-shot Laya **collapses to one action per state**; fine-tuning restores all
  four

*Speaker note:* Confusion matrices make the collapse visually obvious.

---

## Slide 21 — Results: the typed model under hardware limits

`[IMAGE: laya_improvement.png]`

- **Constraint:** single 8 GB GPU → full-encoder fine-tune **OOM**'d → head-only
  fine-tune on ~390 items
- **Gains in the right direction:**
  - macro-F1 **0.345 → 0.466**
  - ECE **0.141 → 0.063** (tree-level calibration)
  - single-action collapse → **all four actions**
- **Honest verdict:** learns the policy's *structure*, but not competitive with
  trees at this data/compute scale (ceiling **not** claimed reached)

*Speaker note:* This is the limitation-with-a-silver-lining slide.

---

## Slide 22 — Results: measured database outcome

`[IMAGE: netcost.png]`

| Method | net cost | read (s) | storage (MB) | build (s) |
|--------|---------:|---------:|-------------:|----------:|
| No-index | 0.1540 | 271.2 | 0 | 0.0 |
| Rule-based | 0.1217 | 140.0 | 1083 | 18.0 |
| **Random Forest** | **0.1126** | 153.9 | 598 | 10.5 |
| **XGBoost** | **0.1123** | 152.7 | 568 | 8.4 |

- Both tree models **beat both baselines** on measured net cost → satisfy the
  outcome criterion

*Speaker note:* Rule-based over-indexes; trees get ~90% of the read gain at ~half
the storage/build.

---

## Slide 23 — Results: both dimensions together

`[IMAGE: two_dimensions.png]`

- Learned models sit in the **best region**: high accuracy **and** low measured
  cost
- The ~0.009 cost gap is small as a scalar but = **~22% of the method spread** and
  reflects **~half the index maintenance cost**
- The scalar understates it because read is weighted 0.5; storage/build only 0.1
  each

*Speaker note:* This is the single most important takeaway slide.

---

## Slide 24 — Implementation (optional deep-dive)

`[IMAGE: sequence_compare.png]` (and optionally `class.png`)

- **Measure once, score every method:** each candidate's two states measured a
  single time (cached); every method scored by **lookup** → fair A/B, no
  re-measuring per method
- Clean module separation: features → labeler → advisors → metrics / outcomes

*Speaker note:* Use if time allows; good for a technical audience.

---

## Slide 25 — Demo (live)

- **Training run** (CPU, no DB): prints the accuracy comparison table + variance
- **Outcome run** (live PostgreSQL): measures states once, prints the net-cost
  table + per-method verdict
- Show: accuracy table → net-cost table → "both dimensions" takeaway

*Speaker note:* Have the two console outputs ready as a fallback if the live run
is slow.

---

## Slide 26 — Challenges encountered

- **Noisy near-tie labels** → fixed with workload archetypes + confidence
  weighting (not more measurement)
- **GPU memory** → head-only fine-tune for the typed model
- **Windows port reservation** blocked 5432 → mapped Postgres to an open host
  port
- **Measurement discipline** → build time outside the window, server-side timing,
  repeat-and-median

*Speaker note:* Shows real engineering, not just results.

---

## Slide 27 — Conclusions & lessons

- **Classical tabular models (RF / XGBoost) are the best advisors** — they win
  **both** accuracy and measured cost
- **Typed decision model** is credible but not yet competitive at this
  data/compute scale
- **Lessons:**
  1. The **label signal**, not the model, was the hard part
  2. **Report raw components** — a tied scalar hid a 2× maintenance-cost gap
  3. **Measure outcomes, not estimates**

---

## Slide 28 — Future work

- Handle **index interactions** (current labeling is per-candidate greedy — the
  main external-validity threat)
- A **closed-loop controller** that re-invokes the model as the workload
  drifts, charging index-change (churn) cost
  - Pre-check confirms the models decide adequately from pre-index features
- Larger GPU + more confident labels → a fair test of the typed model's ceiling

---

## Slide 29 — Resources & Citations

**System / tools**
- PostgreSQL 16 (`pg_stat_statements`, `autovacuum=off`), Docker
- Python: scikit-learn (Random Forest), XGBoost, pandas; Laya typed decision model
- Single 8 GB GPU (typed-model fine-tune); CPU for tabular models

**Key references** (see report for full list)
1. Zhou et al., *Breaking It Down: An In-depth Study of Index Advisors*, VLDB.
2. Wu et al. (Microsoft), *RIB: Robust Learning-based Index Benefit Estimation*,
   SIGMOD.
3. Yu et al., *Can Uncertainty Quantification Improve Learned Index Benefit
   Estimation?* (Beauty).
4. Shi et al., *Learned Index Benefits (LIB)*, VLDB.
5. Zou et al., *Refactoring Index Tuning Process with Benefit Estimation*, VLDB.
6. Wang & Yoneki, *IA2: Instance-Aware RL Index Advisor*, Cambridge.
7. Wang & Yoneki, *AutoIndexer: RL-Enhanced Index Advisor*, Cambridge.
8. Zhao et al., *LLMIA: In-Context LLM Index Advisor*, Renmin Univ. / ByteDance.
9. Zhao et al., *NeurBench: Data & Workload Drift Modeling*, NUS.
10. Wang et al., *Evaluating LLM-Driven Index Tuning on SQL Server (vs. DTA)*.

---

## Image reference (files in `presentation/images/`)

| File | Use on slide(s) |
|------|-----------------|
| `usecase.png` | 12 — system overview |
| `deployment.png` | 13 — components & deployment |
| `sequence_label.png` | 8 — A/B labeling |
| `activity.png` | 14 — per-candidate pipeline |
| `sequence_compare.png` | 24 — implementation deep-dive |
| `class.png` | 24 — implementation (optional) |
| `variance.png` | 18 — evaluation methodology |
| `accuracy_macrof1.png` | 19 — accuracy results |
| `confusion.png` | 20 — per-action behavior |
| `laya_improvement.png` | 21 — typed model under hardware limits |
| `netcost.png` | 22 — measured outcome |
| `two_dimensions.png` | 23 — both dimensions (key takeaway) |

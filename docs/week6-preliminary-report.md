# Week 6 — Preliminary Report: Real-Database-Outcome Comparison

> **Status: preliminary.** This is a results report for the Week-6 deliverable
> (the real-database-outcome comparison), not the final paper. It consolidates
> the Week-6 findings and the net-cost-magnitude analysis. The final
> paper/demo, folding in Weeks 1–5, remains a separate deferred deliverable.
>
> Project: *Evaluating Jev-Like Decision Models for Adaptive Index Lifecycle
> Management* (Jeff Huang, John Yun). Sources: `docs/week6-findings.md`,
> `docs/week6-results.json`, `config/cost_score.yaml`, `docs/experiment-spec.md`.

---

## 1. Purpose

The project judges index advisors on **two** dimensions (`docs/experiment-spec.md`):

1. **Action-prediction accuracy** — does the advisor pick the reference action
   (CREATE / KEEP / DROP / NO-OP)? Settled in Weeks 4–5 (macro-F1).
2. **Real database outcomes** — if you actually *follow* the advisor's
   recommendations, is the measured net cost no worse than the better of the
   {no-index, rule-based} baselines?

A method is only "good" if it wins (or at least does not lose) on **both**. Weeks
4–5 answered dimension 1. **This report answers dimension 2**, measured on a live
PostgreSQL 16, and reaches the study's overall verdict.

---

## 2. Method

### 2.1 The methods compared

- **no-index** — never maintain a candidate index (lower-bound reference).
- **rule-based** — a transparent heuristic with fixed thresholds
  (`config/baselines.yaml`): absent → CREATE if the column is queried often
  enough (`query_frequency ≥ 0.05`), selective enough (`est_selectivity ≤ 0.50`),
  and the workload is not too write-heavy (`write_rate < 0.50`), else NO-OP;
  present → KEEP if it has been scanned at least once (`index_scans ≥ 1`), else
  DROP. This is the primary bar the learned models must beat.
- **Random Forest** and **XGBoost** — the Week-4 trained models, predicting the
  action per held-out candidate with legal-action masking.
- **Laya** — the typed decision model. **Not included in the cost table** (see
  §6); it was already shown not competitive on accuracy in Week 5.

### 2.2 Differential A/B — measure once, score every method

For a single-column candidate, every action lands the index in one of two
resulting states: **PRESENT** (CREATE / KEEP) or **ABSENT** (NO-OP / DROP). So
the measured cost of "method M recommends action A for candidate C" is simply
the cost of the resulting state A produces. We therefore measured each held-out
candidate's two resulting states **once** on the live DB — reusing the Week-3
labeler (`advisor.labeler.label_candidate`), which measures both states under
the Week-2 measurement protocol (warm-up + measured phases, server-side
`pg_stat_statements` timing, repeat-and-median, index DDL/build timed *outside*
the measured window), and scores them with the Week-1 cost objective. Every
method is then scored by lookup-and-sum against the **identical** measured
states. This keeps the comparison a fair A/B and avoids re-measuring per method.

### 2.3 Run configuration

- **432 held-out candidates** = 72 `shifted`-mix scenarios × 6 candidates
  (`split == "test"`, the same held-out mix used in Weeks 4–5).
- `repeats = 4`, `queries_per_pass = 25` (matching the dataset's labeling
  settings, so Week-6 costs are comparable to the reference labels).
- Cost objective (`config/cost_score.yaml`, lower is better):
  `score = 0.5·read + 0.3·write + 0.1·storage + 0.1·build`, each component
  min–max normalized to [0, 1] against calibrated bounds.
- **Net cost = mean per-candidate cost score.**
- Live PostgreSQL 16, `pg_stat_statements` preloaded, `autovacuum=off`, in Docker
  (host port 6432 — Windows reserves the 5423–5522 range that includes 5432).

---

## 3. Headline results

Net cost on the held-out `shifted` mix (lower is better):

| Method | net cost | Δ vs no-index | Δ vs rule-based | meets spec criterion? |
|--------|---------:|--------------:|----------------:|:---------------------:|
| no-index baseline | 0.1540 | — | +0.0323 | reference |
| rule-based baseline | 0.1217 | −0.0323 | — | reference |
| **Random Forest** | **0.1126** | **−0.0414** | **−0.0091** | **yes** |
| **XGBoost** | **0.1123** | **−0.0417** | **−0.0094** | **yes** |

The spec's second "good result" criterion is **net cost no worse than the better
(lower) of {no-index, rule-based}** — here the bar is rule-based at 0.1217.
**Both learned models clear it**, and both are also cheaper than no-index.

Combined with Week 4 (accuracy), the picture across both dimensions:

| Method | Week 4 macro-F1 (↑) | Week 6 net cost (↓) |
|--------|--------------------:|--------------------:|
| no-index | 0.384 | 0.1540 |
| rule-based | 0.493 | 0.1217 |
| Random Forest | **0.861** | 0.1126 |
| XGBoost | 0.851 | **0.1123** |
| Laya (fine-tuned) | 0.466 | — (deferred) |

**RF and XGBoost win both dimensions.** They are the study's recommendation.

---

## 4. Raw-component breakdown — what actually differs

The scalar hides a large qualitative difference. Totals across all 432 held-out
candidates:

| Method | read (s) | write (s) | storage (MB) | build (s) |
|--------|---------:|----------:|-------------:|----------:|
| no-index | 271.2 | 0.536 | 0 | 0.0 |
| rule-based | 140.0 | 0.597 | 1083 | 18.0 |
| Random Forest | 153.9 | 0.544 | 598 | 10.5 |
| XGBoost | 152.7 | 0.540 | 568 | 8.4 |

The story is a **storage/build trade-off**:

- **no-index** pays the most read time (271 s) — fast to maintain, slow to query.
- **rule-based** cuts read time hardest (140 s) by indexing aggressively, but
  overspends on storage (**1.08 GB**) and build time (**18 s**).
- **RF / XGBoost** capture ~90% of rule-based's read gain (153 s, ~10% slower
  reads) at **~45% less storage (~580 MB) and ~45–53% less build time
  (8–10 s)** — by indexing more selectively.

### Action profile (why the storage/build differs)

| Method | CREATE | KEEP | DROP | NO-OP |
|--------|-------:|-----:|-----:|------:|
| no-index | 0 | 0 | 216 | 216 |
| rule-based | 144 | 212 | 4 | 72 |
| Random Forest | 78 | 101 | 115 | 138 |
| XGBoost | 48 | 98 | 118 | 168 |

Rule-based almost never drops (4 DROPs) — it keeps nearly every present index.
The learned models drop/decline far more (RF: 115 DROP + 138 NO-OP; XGBoost: 118
+ 168), which is the source of the storage/build savings. XGBoost is the more
conservative indexer, giving it the lowest build cost and the best net cost by a
hair.

---

## 5. How big is a 0.01 net-cost difference, really?

The learned-vs-rule-based gap (~0.009) looks tiny on a 0–1 scale. It is modest,
but the scalar **understates** the real difference, for three reasons.

### 5.1 Relative to the range, 0.01 is not trivial

The full span across the four methods is 0.1123 → 0.1540 = **0.0417**. So the
RF-vs-rule-based gap of 0.0091 is **~22% of the entire best-to-worst spread**,
and **~7.5% lower cost** relative to rule-based's own value. It is a middleweight
difference, not noise-level.

### 5.2 What 0.01 of scalar means in raw units

Because each component is min–max normalized and weighted, a 0.01 change in the
*scalar* maps to different raw quantities depending on which component moved
(derived from the calibrated bounds in `config/cost_score.yaml`):

| If the 0.01 came entirely from… | raw equivalent (per candidate) |
|---|---|
| read runtime (weight 0.5, span 1.434 s) | ≈ **0.029 s** of read time |
| index storage (weight 0.1, span 14.9 MB) | ≈ **1.5 MB** of index |
| index build (weight 0.1, span 0.63 s) | ≈ **0.063 s** of build |
| write overhead (weight 0.3, span 0.01 s) | ≈ 0.0003 s (writes barely move it) |

So "0.01" is roughly "29 ms of read, or 1.5 MB of storage, per candidate" —
small per decision, summed over 432 decisions.

### 5.3 The weighting is why the scalar looks small

Read carries weight 0.5; storage and build each carry only 0.1. So the learned
models' large *raw* win on storage/build (~half a gigabyte, ~half the build
time) is heavily discounted in the scalar, while their ~10% read deficit is
weighted up. **Under a storage- or write-sensitive weighting the same raw
behavior would produce a larger scalar advantage for the learned models.** The
Week-3 weight-sensitivity machinery (`src/advisor/sensitivity.py`) exists to test
exactly this and could be re-run against these raw components; it was not re-run
for this report.

**Takeaway:** the 0.01 scalar is a modest ~7.5% improvement under a
read-dominated objective — but the robust, large finding is the engineering
trade: **~90% of the read benefit for ~half the storage and build cost.**

---

## 6. Limitations and honesty notes

- **Thin scalar margin / measurement noise.** The ~0.009 learned-vs-rule-based
  gap is small, and many held-out decisions were near-ties at label time
  (PRESENT vs ABSENT within measurement spread), so part of the per-candidate
  difference sits inside noise. The *direction* (learned ≤ rule-based ≤
  no-index) is consistent and the storage/build savings are large and robust;
  the thin read-driven scalar advantage should not be over-claimed.
- **Reference policy, not ground truth.** Net cost is under the declared
  objective and its default weights; a different weighting could shift the
  ranking (see §5.3).
- **Static, per-candidate, no interactions.** Each candidate is scored
  independently; index interactions and workload dynamics over time are not
  captured. The adaptive closed-loop extension is scoped separately in
  `plans/Week 6.1 Plan.md`.
- **Laya not in the cost table.** Week 5 committed no per-row Laya predictions
  and re-running the model needs a GPU (absent on this machine). Laya is already
  not competitive on accuracy, so its cost column is deferred, not blocking.
  `python scripts/compare_outcomes.py --laya-preds <csv> --score-only` folds it
  in if predictions are produced on a GPU.
- **Rule-based is only as good as its thresholds.** Its numbers reflect the
  specific cutoffs in `config/baselines.yaml`; different thresholds would move
  the bar. That tunability is why it is a baseline, not the proposed method.

---

## 7. Conclusion

On the held-out mix, **Random Forest and XGBoost are the best index advisors on
measured database outcomes**, beating both baselines and satisfying the spec's
net-cost criterion. Together with the Week-4 accuracy results, the tractable
tabular models win **both** success dimensions, while the typed decision model
(Laya) is not competitive at this data/compute scale. The cost advantage over
the rule-based heuristic is modest as a weighted scalar (~7.5%) but reflects a
clear practical win: comparable read performance at roughly half the index
storage and build cost.

**Deferred / next:** the final paper and demo (folding in Weeks 1–5), and the
optional adaptive closed-loop extension (`plans/Week 6.1 Plan.md`).

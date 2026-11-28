# Dataset v2 — Findings: Workload Archetypes + `column_write_rate`

**What changed, why, and the measured effect on label quality.** This documents
the move from the first labeled dataset (`decisions.csv`, 384 rows) to the
improved dataset (`decisions_v2.csv`, 864 rows), and the reasoning behind it.

## Problem we were solving

Validation of the first dataset found that **only 12 of 384 labels were
confident** — ~95% were measured *near-ties*, where the chosen action beat the
alternative by less than the measurement noise. The confidence-weighted
"effective sample count" was only **~83 out of 384**, which is too little signal
to train a model on reliably.

Two experiments (logged in `research/`) diagnosed the cause:

1. **"Measure harder" does not help.** Re-labeling the same decisions at larger
   scale and more repeats did *not* raise confidence (effective samples went
   2.8 → 3.0 → 2.1 out of 12 across escalating settings). The near-ties are
   mostly *real*: for a given candidate under a blended workload, the index
   genuinely changes cost very little.
2. **Workload focus is the real lever.** The same candidate (`orders.customer_id`,
   scale 0.3, same repeats) went from **confidence 0.16 under a blended mix** to
   **0.88 under a read-focused workload**. In a blended 10-template mix, any one
   index only touches ~10% of the workload, so its effect dilutes below the
   noise floor. Concentrate the workload on the queries an index serves, and the
   decision becomes decisive.

A follow-up showed the two "directions" are asymmetric:
- **Confident CREATE/KEEP** is easy — a selective read that uses the index gives
  a huge, easy-to-detect speedup (observed up to ~200× faster reads).
- **Confident NO-OP/DROP** is harder — it needs the index to impose a *visible*
  cost, which specifically means **writes to the indexed column** (not writes in
  general). Plain writes to other columns leave the index untouched.

## Two changes

### 1. New feature: `column_write_rate`

`workload_write_rate` counts *all* writes, but only writes that touch the
**indexed column** make an index cost anything. Two scenarios with identical
total write rate but different column targets can have opposite correct actions,
and were previously **indistinguishable to the model** — self-inflicted label
noise.

`column_write_rate` = the fraction of the workload (by weight) whose writes touch
this candidate's column. It is parsed from each write template's SQL (INSERT into
the table, or `UPDATE ... SET <column> = ...`) and threaded end-to-end:
features → decision state → both the tabular row and the Laya `state` (no drift).

### 2. Workload archetypes

The scenario generator now varies the **workload regime** per candidate, not just
mix weights:

| Archetype | Workload | Intent |
|-----------|----------|--------|
| `blended` | the realistic named mix | ambiguous / near-tie middle |
| `focused_read` | reads dominated by queries that use the candidate's column | index decisively helps → confident CREATE/KEEP |
| `write_indexed` | updates dominated by writes to the candidate's column | index decisively costs → confident NO-OP/DROP |

The non-blended archetypes are materialized per candidate at label time (they
depend on the candidate's column); `write_indexed` synthesizes a type-correct
`UPDATE <table> SET <column> = ...` statement.

## Measured effect (old 384 vs v2 864)

| Metric | Old (`decisions.csv`, 384) | v2 (`decisions_v2.csv`, 864) |
|--------|---------------------------:|-----------------------------:|
| Rows | 384 | 864 |
| Effective samples (Σ confidence) | **83** | **351** |
| Confident labels | 12 (3%) | **304 (35%)** |
| Mean confidence | 0.22 | **0.41** |
| Median confidence | 0.20 | 0.36 |
| Max confidence | 0.64 | **0.96** |

**~4× the usable training signal**, and 304 genuinely confident labels instead
of 12.

### Mean confidence by archetype (confirms the mechanism)

| Archetype | n | mean confidence | effective samples |
|-----------|---|----------------:|------------------:|
| blended | 288 | 0.225 | 64.7 |
| focused_read | 288 | 0.522 | 150.2 |
| write_indexed | 288 | 0.474 | 136.4 |

The focused archetypes roughly **double** the confidence of the blended regime —
exactly the diversity effect predicted.

### Reference-action distribution

Overall (all four actions well represented): CREATE 149, KEEP 192, DROP 240,
NO-OP 283.

By archetype (clean and sensible):

| Archetype | CREATE | KEEP | DROP | NO-OP |
|-----------|-------:|-----:|-----:|------:|
| focused_read | 99 | 108 | 36 | 45 |
| write_indexed | 0 | 4 | 140 | 144 |
| blended | 50 | 80 | 64 | 94 |

`focused_read` leans CREATE/KEEP, `write_indexed` leans NO-OP/DROP, `blended`
spreads across all four — the intended behavior.

`column_write_rate` spans 0.00–0.90 across the dataset, so the new feature
carries real discriminating signal.

## How to use this dataset for training

- **Weight by `sample_weight`** (= `confidence`) so the model learns most from
  decisive decisions and discounts near-ties, instead of memorizing coin-flips.
- **Use the `gold` soft labels** in the JSONL for near-tie rows (already emitted)
  rather than forcing a hard label.
- **Confidence-stratified split (optional):** the 304 confident rows make a clean
  evaluation slice / few-shot demonstration pool; the rest train with soft
  labels. The train/test holdout is still by workload mix (`shifted` held out).

## Honest limitations

- `write_indexed` reaches only moderate confidence (~0.47) because the "index is
  bad" signal (write + storage cost) is inherently smaller than the "index is
  good" read speedup. This is a property of the cost objective, not a bug.
- A 95%-write-to-one-column workload is a deliberate stress archetype, not a
  typical OLTP mix. It is included to teach the model the extremes; the
  `blended` archetype supplies realistic ambiguous cases with appropriately low
  weight. This is a modeling choice (teach the boundary vs. reflect realism),
  made explicit rather than hidden.
- Per-candidate greedy labeling still ignores index interactions (documented in
  the experiment spec); unchanged by this work.

## Reproduce

```bash
# Postgres with pg_stat_statements + autovacuum=off must be reachable.
python scripts/calibrate_bounds.py --sample 10 --repeats 4 --queries-per-pass 25
python scripts/generate_labels.py --repeats 4 --queries-per-pass 25 \
    --csv data/decisions_v2.csv --jsonl data/decisions_v2.jsonl
```

Config: `config/scenarios.yaml` (144 scenarios × 6 candidates = 864 decisions,
three archetypes). Deterministic for the fixed `master_seed`.

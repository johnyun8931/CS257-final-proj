# Week 6 — Real-Database-Outcome Comparison: Results

**The project's second success dimension.** Weeks 4–5 settled *action accuracy*
(RF/XGBoost win; Laya is not competitive). Week 6 answers the other question the
spec requires: **following each method's index recommendations, what is the
measured net cost on the held-out mix, versus the no-index and rule-based
baselines?** This is measured on a live PostgreSQL, not inferred from labels.

Accuracy is one dimension; a method is only "good" if it *also* produces
database outcomes no worse than the better of {no-index, rule-based}
(`docs/experiment-spec.md`). This doc reports that second dimension.

## Reproduce

```bash
# live Postgres 16 with pg_stat_statements preloaded + autovacuum=off:
docker run -d --name pg -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres \
  -p 6432:5432 postgres:16 -c shared_preload_libraries=pg_stat_statements -c autovacuum=off
# (host port 6432: Windows reserves 5423–5522, which includes 5432)
$env:PGPORT="6432"; $env:INDEX_ADVISOR_DB="week6"     # + PGHOST/PGUSER/PGPASSWORD

python scripts/compare_outcomes.py --json docs/week6-results.json
# re-score from the cache without re-measuring:
python scripts/compare_outcomes.py --score-only --cache data/week6_state_costs.csv
```

Machine-readable numbers: `docs/week6-results.json`. Measured state-cost cache:
`data/week6_state_costs.csv` (regenerable; gitignored).

## What was built

- `src/advisor/outcomes.py` — DB-free logic: action→resulting-state mapping,
  the cached per-candidate `StateCost`, net-cost aggregation of a method's
  recommendations, and the spec verdict.
- `src/advisor/recommend.py` — gathers each method's per-held-out-candidate
  action from the committed CSV (baselines + RF/XGBoost; Laya optional from a
  predictions file).
- `scripts/compare_outcomes.py` — measures both resulting states per held-out
  candidate **once** on the live DB (reusing the Week-3 labeler), caches them
  (checkpointed per candidate), then scores every method from the cache.
- `tests/test_outcomes.py`, `tests/test_compare_outcomes.py` — DB-free logic
  tests + a `@pytest.mark.db` end-to-end smoke test.

## Method (differential A/B — measure once, score every method)

For a single-column candidate every action lands the index in one of two
resulting states: **PRESENT** (CREATE/KEEP) or **ABSENT** (NO-OP/DROP). So the
measured cost of "method M recommends action A for candidate C" is just the cost
of the resulting state A produces. We therefore measured each held-out
candidate's two states **once** under the Week-2 protocol (reusing
`advisor.labeler.label_candidate`, which already measures both states, applies
index DDL/build-time outside the measured window, and scores with the Week-1
cost objective), then scored all methods as a lookup-and-sum. Every method is
judged against the identical measured states — a fair A/B.

Run: **432 held-out candidates** (72 `shifted`-mix scenarios × 6 candidates),
`repeats=4`, `queries_per_pass=25` (matching the dataset's labeling settings so
costs are comparable to the reference labels), cost weights the default
`w_r=0.5, w_w=0.3, w_s=0.1, w_b=0.1`. Net cost is the **mean per-candidate cost
score** (lower is better).

## Results — net cost on the held-out shifted mix

| Method | net cost | Δ vs no-index | Δ vs rule-based | meets spec? |
|--------|---------:|--------------:|----------------:|:-----------:|
| no-index baseline | 0.1540 | — | +0.0323 | reference |
| rule-based baseline | 0.1217 | −0.0323 | — | reference |
| **Random Forest** | **0.1126** | **−0.0414** | **−0.0091** | **yes** |
| **XGBoost** | **0.1123** | **−0.0417** | **−0.0094** | **yes** |

The spec's second "good result" criterion is **net cost no worse than the better
(lower) of {no-index, rule-based}** — here the bar is rule-based at 0.1217.
**Both learned models clear it**, and both are also cheaper than no-index. So on
the held-out mix, RF and XGBoost win **both** dimensions: action accuracy (Week
4) *and* measured database cost (here).

## Raw-component breakdown (why they win)

Totals across the 432 held-out candidates (read/write seconds, storage bytes,
build seconds):

| Method | read | write | storage (MB) | build (s) |
|--------|-----:|------:|-------------:|----------:|
| no-index | 271.2 | 0.536 | 0 | 0.0 |
| rule-based | 140.0 | 0.597 | 1083 | 18.0 |
| Random Forest | 153.9 | 0.544 | 598 | 10.5 |
| XGBoost | 152.7 | 0.540 | 568 | 8.4 |

The scalar hides nothing: the story is a **storage/build trade-off**, exactly
what reporting raw components is meant to expose.

- **no-index** pays the most read time (271s) because it never indexes — fast to
  maintain, slow to query.
- **rule-based** slashes read time the hardest (140s) by indexing aggressively
  (144 CREATE + 212 KEEP), but overspends on **storage (1.08 GB) and build time
  (18s)** — it indexes things that don't earn their keep.
- **RF / XGBoost** capture almost all of rule-based's read gain (~153s, within
  ~10% of rule-based) at **roughly half the storage (~580 MB) and about half the
  build time (8–10s)**. They index more selectively (RF: 78 CREATE/101 KEEP;
  XGB: 48 CREATE/98 KEEP), dropping or skipping indexes whose cost outweighs
  their read benefit. That selectivity is what gives them the lowest net cost.

## Action profile

| Method | CREATE | KEEP | DROP | NO-OP |
|--------|-------:|-----:|-----:|------:|
| no-index | 0 | 0 | 216 | 216 |
| rule-based | 144 | 212 | 4 | 72 |
| Random Forest | 78 | 101 | 115 | 138 |
| XGBoost | 48 | 98 | 118 | 168 |

Rule-based almost never drops (4 DROPs) — it keeps nearly every present index.
The learned models drop/decline far more (RF 115 DROP + 138 NO-OP; XGBoost 118 +
168), which is where the storage/build savings come from. XGBoost is the more
conservative indexer of the two (fewer CREATE/KEEP), giving it marginally the
lowest build cost and the best net cost by a hair.

## Verdict

**On measured database outcomes, Random Forest and XGBoost are the best
advisors**, beating both baselines and satisfying the spec's net-cost criterion
on the held-out mix. Combined with Week 4 (they also win action accuracy), the
tractable tabular models are the clear recommendation of this study. The margin
over rule-based is modest in the scalar (~0.009, ~7%) but comes with a large
qualitative win: comparable read performance at roughly half the index storage
and build cost.

## Honest limitations

- **Thin margins / measurement noise.** The learned-vs-rule-based net-cost gap
  (~0.009) is small. Many held-out decisions were near-ties at label time
  (PRESENT vs ABSENT within measurement spread), so a chunk of the per-candidate
  differences sit inside noise. The *direction* is consistent (learned ≤
  rule-based ≤ no-index) and the storage/build savings are large and robust, but
  the scalar read/write advantage should not be over-claimed.
- **Reference policy, not ground truth.** Net cost is under the declared
  objective and its default weights; a different weighting could shift the
  ranking (the Week-3 sensitivity machinery exists to test this and was not
  re-run here).
- **Static, per-candidate, no interactions.** Each candidate is scored
  independently; index interactions and workload *dynamics over time* are not
  captured. The adaptive (closed-loop) extension is scoped separately in
  `plans/Week 6.1 Plan.md`.
- **Laya not included.** Week 5 did not commit per-row Laya predictions and
  re-running the model needs a GPU (absent on this machine); Laya is already not
  competitive on accuracy, so its outcome column is deferred, not blocking.
  `compare_outcomes.py --laya-preds <csv>` will fold it in if predictions are
  produced on a GPU.
- **Report deferred.** Per the run's scope, the final paper/demo write-up is not
  part of this deliverable.

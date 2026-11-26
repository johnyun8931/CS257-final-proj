# Synthesis — A Better Advisor and a Better Training Dataset

This is the report back on the research question: *given what the 2022–2026
literature does, is there a better way to build our index advisor and,
especially, the dataset we train the neural network on?*

Short version: **the advisor architecture is sound and matches the field; the
dataset-generation method is where the literature says we can do materially
better.** Our current weakness (300+/384 labels are coin-flip near-ties) is a
named, studied problem, and there are concrete, proven fixes.

---

## 1. Is our advisor design reasonable? — Mostly yes

Every modern advisor decomposes into three blocks (paper 01, restated by 08):
**candidate generation → index selection → benefit estimation.** Mapping ours:

| Block | Ours | Verdict |
|-------|------|---------|
| Candidate generation | single-column, rule-based from WHERE/JOIN/GROUP BY/ORDER BY | Fine for scope; the field uses multi-column + budgets, but single-column keeps the action space tractable — an acceptable, stated simplification. |
| Index selection | per-candidate argmin of the cost score (greedy) | Weakest point: ignores **index interactions** (papers 01, 07 show joint tuning ≫ per-query). Acceptable for a course project if documented. |
| Benefit estimation | measured A/B replay → declared cost score → reference label | This is our real contribution and it's well-aligned: the field is actively moving *toward* measured/learned benefit and *away* from raw optimizer what-if (papers 02–05, 08). |

**Decision models for index tuning are a live, credible research direction**
(LLMIA, paper 08; LLM-vs-DTA, paper 10), so the Laya bet is not naive. The
cautionary note (paper 10): such models show **high variance**, so reliability /
calibration must be measured, not just average accuracy.

**We are NOT switching to RL** (papers 06, 07). RL needs an online reward and no
labeled dataset; our thesis is supervised typed-decision-model vs. tabular
models. We borrow RL *ideas* (workload modeling, action masking, workload
compression) but keep the supervised framing.

---

## 2. The dataset is the real opportunity — 5 concrete upgrades

Our validated problem: at the current scales, the index's measured benefit is
small relative to run-to-run timing noise, so the score gap sits inside the
measurement spread and the hard `reference_action` is a coin-flip (only 12/384
confident). The literature addresses this head-on.

### Upgrade A — Label the **differential benefit**, with confidence (papers 02, 04)
Train on the **delta** (with-index minus without-index cost) rather than a hard
argmin action. The delta cancels shared overhead/noise (we already measure it in
the A/B labeler — we just throw it away when we collapse to a hard label).
Carry the **measured spread → label confidence** into training as a sample
weight. RIB (02) shows this directly mitigates noisy/conflicting labels.
> Action: export per-decision benefit delta + confidence; weight samples by
> confidence; down-weight or drop near-zero-delta rows from the hard-label set.

### Upgrade B — Quantify uncertainty and spend budget where it matters (papers 03, 05)
Replace the binary `confident` flag with a **continuous uncertainty**
(gap / spread). Then run an **adaptive measurement budget**: cheap pass for
everything, expensive re-measurement (more repeats / bigger scale) only for the
uncertain decisions. Beauty (03) shows uncertainty-routing eliminates worst-case
outcomes and triples best-case; Refactoring (05) shows cheap-first/expensive-
only-where-needed is how the field affords large datasets.
> Action: add a continuous confidence column; re-measure only uncertain rows.

### Upgrade C — Use HypoPG what-if as a cheap tier + cross-check (papers 05, 08)
PostgreSQL's **HypoPG** gives hypothetical-index plans without building the
index (near-free). Use it as (i) a cheap benefit pre-filter so we only pay for
real replay where it's ambiguous, and (ii) an independent cross-check on CREATE
decisions — agreement raises confidence, disagreement flags a conflict to
de-noise. Keep real measurement as the ground signal (estimates ≠ latency,
papers 04, 08), but let the cheap estimate triage.
> Action: add a HypoPG pre-pass; reconcile with measured replay.

### Upgrade D — Make scenarios **drift-based**, not ad-hoc jitter (paper 09)
NeurBench reframes dataset diversity as **measurable drift**: vary workload
(read/write ratio, template emphasis) and data (column skew → selectivity) along
a controlled drift axis, **preserving data correlations**. This turns our
`shifted`-mix holdout into a principled generalization test and gives the NN
varied-but-realistic situations instead of random weight perturbations.
> Action: replace ±30% jitter with a drift parameter; introduce column skew via
> the seed data distribution; evaluate accuracy vs. drift magnitude in Week 6.

### Upgrade E — Curate a **demonstration pool** of high-confidence labels (paper 08)
LLMIA's demonstration pool reframes our "only 12 confident labels" as an asset:
those are **gold demonstrations**. Use them for (i) a zero-fine-tune few-shot
base-Laya baseline and (ii) a clean evaluation slice. Low-confidence rows go to
the soft-`gold` training path; high-confidence rows anchor eval and few-shot.
> Action: split the dataset by confidence; confident → demonstrations + clean
> eval; near-tie → soft-label training only.

---

## 3. Recommended end-to-end recipe (priority order)

1. **Fix the signal, not just the scale.** Export differential benefit +
   continuous confidence (A); weight/soft-label by it (A, B). This alone
   addresses the coin-flip problem most directly and is cheap to implement.
2. **Adaptive budget + HypoPG triage** (B, C) → more scenarios and more repeats
   where they matter, within the same compute.
3. **Drift-based scenario generation** (D) → realistic diversity and a proper
   generalization holdout.
4. **Confidence-stratified dataset split** (E) → clean eval + few-shot baseline;
   keep soft labels for training the rest.
5. **Report variance/calibration as headline metrics** (paper 10, 03), not just
   macro-F1 and average net cost.

None of these change the project's thesis (Laya vs. tabular models on a declared
cost objective). They change **how the labels are produced and weighted**, which
is exactly where the field says the quality lives.

---

## 4. What to keep exactly as-is (validated by the literature)

- Measured outcomes as the label source; `explain_*` kept as **features only**
  (papers 04, 08: estimates ≠ latency).
- Differential A/B measurement on cloned states (papers 02, 04).
- Declared cost objective + weight-sensitivity reporting (paper 01: benefit
  signal is the crux; be explicit about it).
- Action masking by index state (paper 06).
- Train/test holdout by workload (paper 09 formalizes this as drift).
- One canonical decision state → tabular + Laya views (no drift between model
  families).

---

## 5. Honest scope note

The per-candidate greedy labeling that ignores **index interactions** is our
clearest theoretical gap (papers 01, 07 quantify how much joint tuning beats
isolated tuning). For a 6-week course project this is a reasonable, documented
simplification — but the final report should name it as the main threat to
external validity and cite AutoIndexer (07) / Breaking-It-Down (01) as the
evidence for why it matters.

# Learned Index Benefits: Machine Learning Based Index Performance Estimation (LIB)

- **Authors:** J. Shi et al.
- **Venue / Year:** PVLDB Vol. 15 (VLDB 2022)
- **PDF:** https://www.vldb.org/pvldb/vol15/p3950-shi.pdf
- **Relevance to us:** ★★★★ (feature design + replacing what-if with a learned estimator)

> Note: summarized and rephrased from the public abstract/excerpt for licensing
> compliance.

## Problem

Index selection needs to know, for each candidate, **how much it will help**.
The standard approach calls the optimizer's "what-if" API to estimate the cost
of a query under a hypothetical index. These optimizer estimates are often
**inaccurate** (the optimizer's cost model is not actual runtime) and calling
them repeatedly is expensive.

## Key idea

Train an ML model — a **Learned Index Benefit (LIB)** estimator — to predict the
benefit of an index directly, learning a better signal than the optimizer's
what-if estimate, using features derived from the query and the candidate index.

## What it says about datasets / training signal

- The training signal is the **benefit of an index** (improvement in cost/
  latency), learned from executed or estimated examples.
- Feature engineering matters: query structure + candidate-index properties
  drive the prediction.
- Core message echoed by later work: **optimizer estimates ≠ real latency**, so
  learning from (or validating against) real execution produces better signal.

## What we can borrow

- **Feature set overlap.** Our decision-state features (query frequency,
  estimated selectivity/cardinality, EXPLAIN startup/total cost, plan rows,
  index existence/size/usage, write rate) align with the LIB feature philosophy.
  Validates our feature choices.
- **The estimated-vs-actual gap is the whole point.** Our project is essentially
  testing whether a decision model can beat optimizer estimates by learning from
  **measured** outcomes — the same motivation as LIB. We explicitly keep
  `explain_*` as *features* (inputs) and never as the *label*, which is the
  correct separation LIB implies.
- **Benefit (delta) as the target**, not absolute cost — see RIB and the
  differential-measurement theme.

## Difference from us

LIB predicts a continuous benefit for index *selection under a budget*; we
predict a discrete lifecycle *action* (CREATE/KEEP/DROP/NO-OP). But the label
quality lesson transfers directly: learn from measured benefit deltas, not
optimizer estimates.

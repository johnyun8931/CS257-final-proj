# NeurBench: Benchmarking Learned Database Components with Data and Workload Drift Modeling

- **Authors:** Zhanhao Zhao, Haotian Gao, Naili Xing, Lingze Zeng, Meihui Zhang, Gang Chen, Manuel Rigger, Beng Chin Ooi (NUS; BIT; Zhejiang)
- **Venue / Year:** arXiv 2025 (2503.13822). Related: DriftBench (2510.10858)
- **Link:** https://arxiv.org/html/2503.13822v2
- **Relevance to us:** ★★★★ (how to generate varied, realistic workloads/scenarios — our dataset-diversity lever)

> Note: summarized and rephrased from the public abstract/intro for licensing
> compliance.

## Problem

Learned DB components (learned indexes, learned optimizers, learned concurrency
control) are trained on **static** datasets, but real databases **drift**: data
changes via inserts/updates/deletes, and workloads change in query patterns and
arrival rates. Existing benchmarks ignore or oversimplify drift, so they can't
tell you whether a learned component stays good as things change.

## Key idea: NeurBench

- Introduce a quantifiable **drift factor** to measure data drift and workload
  drift.
- A **drift-aware data and workload generation framework** that simulates
  realistic drift **while preserving inherent correlations** in the data (so the
  generated workload isn't random noise but a plausible evolution).
- Use it to evaluate learned optimizers, learned indexes, and learned CC under
  controlled drift.

## Why it matters for our dataset

Our scenario generator varies mix, start index-state, scale/seed, and
per-template frequency jitter. NeurBench says the *right* axis of variation for
a learned DB component is **drift** — controlled, measurable change in both data
distribution and query pattern — and that the generated variation should keep
realistic correlations rather than perturbing weights arbitrarily.

This connects straight to our success criteria: we hold out the `shifted` mix as
a train/test split. NeurBench formalizes that intuition (train on one drift
state, test on another) and gives a principled knob (drift factor) for how far
apart train and test should be.

## What we can borrow

- **Reframe our frequency jitter as drift.** Instead of ad-hoc ±30% weight
  jitter, generate scenarios along a measurable **workload-drift** axis
  (e.g. gradually shift read/write ratio and per-template emphasis) and a
  **data-drift** axis (column skew / selectivity shifts via seeds). This makes
  our holdout a genuine generalization test, not just "a different random mix."
- **Preserve correlations.** When we vary selectivity/cardinality, do it by
  changing the data distribution coherently (e.g. skew `status` or `country`
  frequencies), not by perturbing unrelated features independently.
- **Report generalization under drift.** Evaluating our models on increasing
  drift (not just baseline vs one shifted mix) would be a strong, modern
  evaluation and differentiates the project.

## Concrete actions for our project

1. Add a **drift axis** to `scenarios.yaml`: parameterize how far the test
   scenarios drift from training (read/write ratio, template emphasis, column
   skew), rather than one fixed `shifted` mix.
2. When introducing column skew for selectivity variety, change the **seed data
   distribution** coherently so correlations are preserved (NeurBench's point).
3. In Week 6, report model accuracy/net-cost as a function of drift magnitude.

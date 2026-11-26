# RIB: Robust Learning-based Index Benefit Estimation

- **Authors:** Microsoft Research (Wu et al.)
- **Venue / Year:** Microsoft Research publication, 2025
- **Link:** https://www.microsoft.com/en-us/research/publication/rib-robust-learning-based-index-benefit-estimation/
- **Relevance to us:** ★★★★★ (directly about our noisy / near-tie label problem)

> Note: summarized and rephrased from the paper's public abstract for
> licensing compliance.

## Problem

Learned index-benefit estimators are proposed to replace the "what-if" optimizer
API. They are more accurate, **but they need large amounts of query-execution
telemetry as training data, and that telemetry often contains noisy or
conflicting labels** that confuse the trained model. In other words: the exact
problem we hit — measured outcomes for "the same decision" disagree run to run,
and the model learns the noise.

## Key idea

A **robust** learning-based benefit estimator that is explicitly designed to
cope with noisy and conflicting labels in the training telemetry, rather than
assuming the measured benefit is clean ground truth.

## Why this is the most relevant paper to our dataset problem

Our validation found that 300+/384 of our labels are effective coin-flips: the
measured cost difference between two actions is within the measurement spread,
so the hard `reference_action` is dominated by noise. RIB names this as a
first-class problem for learned benefit estimators and treats **label noise as
something to model and mitigate**, not ignore.

## What we can borrow

- **Treat label noise as a modeling target, not an afterthought.** Our near-tie
  handling (soft `gold` probabilities instead of a forced hard label) is exactly
  the right instinct; RIB validates it and pushes further — de-duplicate /
  reconcile conflicting labels for the *same* decision state before training.
- **Collect repeated measurements per decision and aggregate** (we already do
  median + IQR). RIB's lesson: carry that spread into training, e.g. weight a
  sample by its label confidence, or drop/robustify samples whose repeated
  measurements conflict.
- **Prefer differential signal.** A benefit estimator should learn the *delta*
  (with-index vs without-index) rather than an absolute cost; the delta cancels
  shared noise. Our A/B labeler already measures the delta — we should feed the
  delta (and its confidence) to the model, not just the hard argmin.

## Concrete actions for our project

1. Keep repeated measurements; export per-decision **label confidence** (we have
   it) and **weight training samples by it**, or filter very-low-confidence rows
   out of the hard-label training set.
2. For near-ties, train on `gold` soft labels (we already emit them) so the
   model is not forced to memorize a coin-flip.
3. Consider a "conflict check": if the same (scenario, candidate) state yields
   different reference actions across seeds, mark it conflicting and down-weight.

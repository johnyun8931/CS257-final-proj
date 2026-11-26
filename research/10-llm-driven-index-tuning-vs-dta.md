# Evaluating the Practical Effectiveness of LLM-Driven Index Tuning on Microsoft SQL Server

- **Authors:** Wang et al. (with Microsoft, re: Database Tuning Advisor / DTA)
- **Venue / Year:** PVLDB Vol. 19 (VLDB 2026)
- **PDF:** https://www.vldb.org/pvldb/vol19/p4049-wang.pdf
- **Relevance to us:** ★★★★ (reality check on decision-model/LLM index tuning — variance is the enemy)

> Note: summarized and rephrased from the public abstract for licensing
> compliance.

## Problem

Can an LLM-driven index tuner actually beat a mature commercial tuner (Microsoft
DTA, which uses a what-if API)? The paper evaluates LLM-driven index tuning
head-to-head with DTA on SQL Server.

## Key findings (from abstract)

- In several cases, LLMs **found configurations that significantly beat DTA** on
  actual execution time — the upside is real.
- **But** LLM recommendations suffer from **high variance in quality** — the same
  approach can produce great or poor recommendations across runs/cases.

## Why this matters to us (sober, cautionary)

This is the closest real evaluation of "a general model making index decisions"
vs. a battle-tested tuner, and the headline is **variance**. Our project makes a
similar bet with Laya. The lesson is twofold:

1. **A decision model can win** — so the project's hypothesis is not naive.
2. **Variance/reliability is the thing to measure and control** — which is
   exactly why our success criteria include **probability calibration** and
   why label quality / uncertainty (papers 02, 03) matter so much. A model that
   is sometimes brilliant and sometimes bad is not deployable; reporting *when*
   it is reliable is the real contribution.

## What we can borrow

- **Make variance a first-class metric.** Beyond macro-F1 and net cost, report
  the **variance/stability** of our model's recommendations across repeated runs
  and across drift — not just the average. This paper legitimizes that as a
  headline result.
- **Calibration is the mitigation.** If the model reports *calibrated* confidence
  (Laya does; our criteria assess it), a high-variance model is still useful
  because you know when to trust it. Tie this back to Beauty (paper 03).
- **Temper claims.** Even SOTA LLM tuners don't uniformly beat a mature tuner;
  our comparative framing ("is Laya competitive with tabular models," not "Laya
  is best") is the right, defensible claim.

# AutoIndexer: A Reinforcement Learning-Enhanced Index Advisor Towards Scaling Workloads

- **Authors:** Taiyi Wang, Eiko Yoneki (University of Cambridge)
- **Venue / Year:** arXiv 2025 (2507.23084)
- **Link:** https://arxiv.org/html/2507.23084v1
- **Relevance to us:** ★★★ (workload compression; a key idea for cheaper dataset generation)

> Note: summarized and rephrased from the public abstract/intro for licensing
> compliance.

## Problem

RL-based index advisors struggle with **scaling workloads** — thousands of
queries per tuning request — because the action space grows combinatorially and
trial-and-error (optimizer cost-model calls) becomes very expensive. The paper
measures how optimizer-call overhead and configuration-space exploration blow up
as workload size grows.

## Key idea: AutoIndexer

Combines three things to scale index selection:

1. **Workload compression** — operate on a representative compressed workload
   instead of all queries, cutting search complexity with little loss in index
   quality.
2. **Query optimization** + specialized **RL models** on top of the compressed
   workload.

## Results (from abstract)

- Up to **95% end-to-end query-time reduction** vs. no-index baselines.
- ~20% better workload-cost savings than SOTA RL advisors while **cutting tuning
  time by >50%**.
- A notable observation (Fig. 1): tuning two queries *jointly* can yield 91%
  improvement, while tuning either alone yields only ~43–50% — **index
  interactions matter** (shared multi-attribute indexes).

## What we can borrow

- **Workload compression → cheaper dataset generation.** Our labeler replays a
  full mix per decision. If we compress the workload to a representative subset
  of templates/parameter bins first, each measured replay is cheaper, so we can
  afford more scenarios and/or more repeats — directly improving our dataset's
  size and confidence within a fixed time budget.
- **Index-interaction evidence.** AutoIndexer quantifies how much joint tuning
  beats per-query tuning. This is concrete support for the limitation we already
  document: our **per-candidate greedy** labels ignore interactions. For the
  course project this is an acceptable scope cut, but the report should cite this
  as the known cost of that simplification.

## Difference from us

Same RL caveats as IA2 (paper 06): online reward, no supervised dataset. We take
the *workload-compression* idea, not the RL framework.

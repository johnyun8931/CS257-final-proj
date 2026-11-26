# IA2: Instance-Aware Index Advisor with Reinforcement Learning for Diverse Workloads

- **Authors:** Taiyi Wang, Eiko Yoneki (University of Cambridge)
- **Venue / Year:** EuroMLSys '24 (ACM), April 2024
- **Links:** https://arxiv.org/abs/2404.05777 · DOI 10.1145/3642970.3655839
- **Relevance to us:** ★★★ (RL alternative; workload modeling; one of our proposal's baselines [4])

> Note: summarized and rephrased from the public abstract/intro for licensing
> compliance.

## Problem

Index selection (choosing the best subset of candidate indexes, including
multi-attribute ones, under a storage/count budget) is NP-hard with a huge
action space. RL is promising for navigating this space but suffers from long
training and difficulty reaching good configurations as candidates grow.

## Key idea: IA2

A deep-RL index advisor built on a **TD3-TD-SWAR** model:

- A **comprehensive workload model** so the agent generalizes to unseen
  workloads ("instance-aware").
- **Adaptive action masking** (state-wise action pruning) to shrink the
  effective action space the agent must search.

## Results (from abstract)

- On TPC-H, ~40% runtime reduction vs. no indexes, and ~20% improvement over
  prior state-of-the-art DRL index advisors.

## How it builds training signal

- RL learns from **reward = measured/estimated workload cost improvement** by
  trial-and-error over configurations — no pre-labeled dataset; the environment
  (DB + cost model) supplies the signal online.

## What we can borrow

- **Workload representation.** IA2's emphasis on a rich workload model that
  generalizes to unseen workloads is relevant to how we encode the decision
  state — our features are per-candidate; a richer workload-level context could
  help the model generalize across mixes.
- **Action masking = our allowed-action rule.** We already mask actions by index
  state (absent ⇒ {CREATE, NO-OP}; present ⇒ {KEEP, DROP}). IA2 shows action
  masking is a known, effective technique — good validation of that design.

## Why we are NOT switching to RL (decision worth recording)

- RL needs an **online environment and reward**, and is sample-hungry and
  unstable to train (the paper's own motivation). Our project's thesis is a
  **supervised typed-decision model (Laya) vs. tabular models**, which needs a
  **labeled dataset** — a fundamentally different setup. IA2 is a useful
  *baseline family* and a source of ideas (workload modeling, masking), not a
  replacement for our approach. It is reference [4] in our proposal.

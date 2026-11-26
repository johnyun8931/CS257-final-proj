# Research Log — ML Solutions for Index Management

Recent (2022–2026) literature relevant to this project: using ML to decide index
lifecycle actions (CREATE / KEEP / DROP / NO-OP) for a changing database
workload, with a focus on **how to build a better training dataset** for the
learned advisor.

Each paper has its own file with: citation, problem, method, how it builds its
dataset / training signal, results, and **what we can borrow**. A synthesis of
the recommendations is in [`SYNTHESIS.md`](SYNTHESIS.md).

## Papers logged

| # | File | Paper | Venue / Year | Why it matters to us |
|---|------|-------|--------------|----------------------|
| 1 | [01-breaking-it-down-index-advisors.md](01-breaking-it-down-index-advisors.md) | Breaking It Down: An In-depth Study of Index Advisors | VLDB 2024 | The authoritative taxonomy (candidate generation → selection → benefit estimation); frames where our advisor sits |
| 2 | [02-rib-robust-index-benefit-estimation.md](02-rib-robust-index-benefit-estimation.md) | RIB: Robust Learning-based Index Benefit Estimation | Microsoft Research 2025 | Directly addresses **noisy/conflicting labels** — our exact near-tie problem |
| 3 | [03-beauty-uncertainty-index-benefit.md](03-beauty-uncertainty-index-benefit.md) | Can Uncertainty Quantification Improve Learned Index Benefit Estimation? (Beauty) | arXiv 2024 → TKDE 2025 | Uncertainty-aware labels; how to treat low-confidence estimates |
| 4 | [04-learned-index-benefits-LIB.md](04-learned-index-benefits-LIB.md) | Learned Index Benefits: ML-Based Index Performance Estimation (LIB) | VLDB 2022 | Replaces what-if with a learned benefit estimator; feature design |
| 5 | [05-refactoring-index-tuning-benefit-estimation.md](05-refactoring-index-tuning-benefit-estimation.md) | Refactoring Index Tuning Process with Benefit Estimation | VLDB 2024 | Cheaper/more accurate benefit estimation than what-if |
| 6 | [06-ia2-instance-aware-rl-index-advisor.md](06-ia2-instance-aware-rl-index-advisor.md) | IA2: Instance-Aware Index Advisor with RL | EuroMLSys 2024 | RL alternative; workload modeling + action masking |
| 7 | [07-autoindexer-rl-scaling-workloads.md](07-autoindexer-rl-scaling-workloads.md) | AutoIndexer: RL-Enhanced Index Advisor Towards Scaling Workloads | arXiv 2025 | Workload compression; scaling the action space |
| 8 | [08-llmia-in-context-llm-index-advisor.md](08-llmia-in-context-llm-index-advisor.md) | LLMIA: Out-of-the-Box Index Advisor via In-Context Learning with LLMs | arXiv 2025 | Closest analogue to our Laya (decision-model) approach; demonstration pool |
| 9 | [09-neurbench-drift-workload-generation.md](09-neurbench-drift-workload-generation.md) | NeurBench: Benchmarking Learned DB Components with Data/Workload Drift | arXiv 2025 | **Drift-aware workload generation** — how to build varied, realistic scenarios |
| 10 | [10-llm-driven-index-tuning-vs-dta.md](10-llm-driven-index-tuning-vs-dta.md) | Evaluating LLM-Driven Index Tuning on Microsoft SQL Server | VLDB 2026 | Reality check: LLM/decision-model variance vs. a mature tuner |

## One-line takeaway

The strongest, most consistent lesson across these papers for **our dataset
problem**: stop treating estimated/near-tie outcomes as hard labels — measure
**differential benefit**, quantify **uncertainty**, de-noise **conflicting
labels**, and generate **varied, drift-aware workloads**. Details and a concrete
plan for our project are in [`SYNTHESIS.md`](SYNTHESIS.md).

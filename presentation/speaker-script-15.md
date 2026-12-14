# Speaker Script — 15-Slide Deck

**Project:** Learned vs. Heuristic Index-Lifecycle Advisors for PostgreSQL
**Author:** John Yun — CS257 Database Systems

> What to *say* on each slide, paced for ~15 minutes. Target times are a guide
> (they sum to ~14:30, leaving slack). Write these as talking points, not a
> word-for-word read — the phrasing is natural so you can speak it, but trim to
> your own voice. Each entry notes the slide title and the figure, if any.

**Pacing map (minutes):**
1: 0:45 · 2: 1:00 · 3: 0:45 · 4: 1:00 · 5: 1:15 · 6: 1:15 · 7: 1:00 ·
8: 1:00 · 9: 0:45 · 10: 1:00 · 11: 1:00 · 12: 1:15 · 13: 1:00 · 14: 1:15 ·
15: 1:15 → ≈ 14:30

---

## Slide 1 — Title (0:45)

"Hi, I'm John Yun. My project asks a simple-sounding database question with a
surprisingly tricky answer: *which indexes should a database keep?*

Indexes make reads faster, so it's tempting to add a lot of them — but each one
has a cost. So I built and compared several automated advisors that decide when
to create, keep, drop, or leave an index alone. And the key thing: I didn't just
check whether they pick the 'textbook' answer — I measured the actual cost of the
database that results from following their advice."

*Transition:* "Let me start with why this decision is hard."

---

## Slide 2 — The problem & why it's hard (1:00)

"An index is a trade-off. It speeds up selective reads on a column, but it slows
down every write that touches that column, it takes storage, and it costs time to
build. So more indexes is *not* automatically better.

And workloads change — a column worth indexing when the system is read-heavy can
be pure overhead when writes spike. So for each candidate column a DBA faces a
repeating decision: create it, keep it, drop it, or do nothing.

Three things make this genuinely hard. First, there's **no universally correct
answer** — it depends on what you're optimizing. Second, the benefit of an index
is often **tiny compared to timing noise**, so naively labeling the 'best' action
is unreliable. Third, the database's own **cost estimates don't match real
runtime** — so you have to actually measure. Those three problems shape every
design decision I'll show you."

---

## Slide 3 — Background & where this fits (0:45)

"Quick grounding in the field. Modern index advisors have three parts: generating
candidate indexes, selecting among them, and **estimating the benefit** of each —
and that last part, benefit estimation, is where the active research is.

For the decision itself, there are two credible model families: classical
**tabular machine learning** like random forests and gradient-boosted trees, and
newer **typed or LLM-style decision models**. One important caution from the
literature is that these newer models are **high-variance**, so you have to report
*calibration* — whether the model's confidence is trustworthy — not just average
accuracy. I do that."

---

## Slide 4 — Research question & goal (1:00)

"So here's my research question: *Can a supervised decision model choose
index-lifecycle actions as well as classical tabular models and a rule-based
heuristic, while keeping performance and index costs competitive?*

The important design choice is in how I judge 'as well as.' I use **two
independent criteria**. One: **action accuracy** — does the advisor agree with a
reference policy I derive from measurements? Two: **real database outcome** — if
you actually follow its recommendations, what's the measured cost?

And a method only counts as *good* if it wins, or at least holds its own, on
**both**. Being right on paper isn't enough if the database it produces is
expensive."

---

## Slide 5 — Setup & the shared ruler (1:15)

"The setup. I decide one single-column index at a time. If the index is absent,
the choices are create or no-op; if it's present, keep or drop. I use a small
order-processing schema with six candidate indexes, and two workload mixes — a
read-heavy 'baseline' and a write-heavier 'shifted' mix. I **train on one and
test on the other**, so the test is genuine generalization to a workload the model
never saw.

The piece that ties everything together is a single **declared cost objective**:
a weighted score of read time, write overhead, storage, and build time — lower is
better. I weight reads most heavily, at one-half. The crucial part is that this
*same* objective scores the training labels, the baselines, and the models'
recommendations — so every method is measured with the identical ruler. And I
always report the raw components too, so a trade-off like 'faster reads but much
slower writes' is never hidden behind the single number."

---

## Slide 6 — Dataset generation: A/B measurement (1:15)

*(Figure: sequence_label.png)*

"How do I get training labels without a 'ground truth'? I **measure** them. For
each candidate, I try every allowed action and record which one gives the lowest
measured cost — that becomes the reference label.

Here's the trick that makes it reliable. A single-column index is either present
or absent — only two possible states. So I measure each state once: build the
index, replay the workload, measure; then drop it, replay, measure. Because it's
the *same* workload on database states that differ *only* in that index, all the
shared overhead cancels out — this is a differential A/B measurement. And I time
the index *build* outside the measured window, so build cost never contaminates
the read and write numbers.

One more thing: each label carries a **confidence**, based on how big the cost gap
is relative to measurement noise. A clear winner gets a confident label; a
near-tie gets a soft label instead of a forced guess."

---

## Slide 7 — Dataset: key insight + numbers (1:00)

"This slide is the hardest lesson of the project. At first, almost all my labels
were coin-flips. The reason: under a realistic *blended* workload, any one index
only touches about ten percent of the queries, so its effect is buried in timing
noise. And — this surprised me — **measuring harder didn't help.** More repeats,
bigger scale: no improvement.

What *did* work was changing the **workload**, not the measurement. So I generate
three archetypes per candidate: a blended one, a read-focused one where the index
clearly helps, and a write-focused one where it clearly hurts. That roughly
doubled my label confidence.

The final dataset: 864 decisions, 304 of them confident, split 432 for training
and 432 for the held-out test — split by workload mix, never randomly."

---

## Slide 8 — Features & shared state (1:00)

"Each decision is described by eleven features pulled live from the database and
workload. There are workload rates, the optimizer's cost *estimates*, and catalog
stats like whether the index exists and how often it's been used.

Two things to highlight. First, one feature I added, **column write rate** — the
fraction of writes that hit *this specific column* — because the *total* write
rate can't tell whether writes actually touch the indexed column, and that
distinction decides whether you should drop an index. Second, the optimizer's cost
estimates are used as **inputs only, never as the answer** — because, as the
literature shows, those estimates don't match real runtime.

Finally, all of this comes from one canonical state object, serialized into two
views — a table row for the tree models, and a typed question for the decision
model — so both model families see *exactly* the same information."

---

## Slide 9 — Architecture (0:45)

*(Figure: deployment.png)*

"Quick architecture tour. A CPU workstation runs the toolkit — feature
extraction, workload replay, the cost model, the labeler, the tree models, and the
comparator — plus the committed dataset. The measured database is a **disposable
PostgreSQL in Docker**, with the stats extension preloaded and autovacuum off so
background work doesn't pollute the timings. The typed decision model runs on an
optional GPU host and just reads the committed dataset — so the model never
couples into the measurement path. Everything is isolated and reproducible."

---

## Slide 10 — Methods compared (1:00)

"Here are the four methods. Two baselines: a **no-index** policy that never keeps
an index — that's the floor — and a **rule-based heuristic** with simple
thresholds on query frequency, selectivity, and write rate.

I want to defend choosing that heuristic as the bar to beat. It's **interpretable**
— it mirrors the rules of thumb a human DBA actually uses — it consumes the
**exact same features** the ML models get, so the comparison is fair, and its
thresholds are **tunable**, so it's a real baseline, not a straw man.

Then the learned models: a **random forest**, **XGBoost**, and the **typed
decision model**, which answers in a single forward pass with calibrated
probabilities and no text generation. Every method answers the same legal question
over the same state."

---

## Slide 11 — Training & evaluation setup (1:00)

*(Figure: variance.png)*

"Training and evaluation. I train only on the baseline mix and test on the
held-out shifted mix. A few deliberate choices: I **exclude the archetype label**
from the features — it's a dataset-construction knob a real advisor wouldn't see,
so including it would leak. I **mask illegal actions** at prediction time, and I
**weight training by label confidence** so near-ties count less.

Because the dataset is modest, I report variance two ways: cross-validation on the
training data and multiple random seeds on the test set. This chart shows them —
the cross-validation points and the held-out points land in the same place, which
means the models generalize rather than overfit. And I evaluate on both axes:
accuracy with macro-F1 and calibration, plus the measured net cost."

---

## Slide 12 — Results: action accuracy (1:15)

*(Figure: accuracy_macrof1.png)*

"First results axis: accuracy, as macro-F1 against the reference policy. The
no-index floor is 0.38. The rule-based heuristic — the bar — is 0.49. Both tree
models are up around **0.85 to 0.86** — they beat the heuristic by about 0.36,
which is a large margin. They're also well-calibrated, with calibration error
under 0.05, and no single action collapses.

Why does the heuristic do so poorly on the test mix? Because its fixed thresholds
were implicitly tuned for read-heavy conditions. When writes rise, it almost never
correctly drops an index — it's brittle exactly where a learned model adapts. The
typed model's two rows I'll come back to on the next slide."

---

## Slide 13 — Typed model under hardware limits (1:00)

*(Figure: laya_improvement.png)*

"The typed decision model deserves an honest slide. I was constrained to a single
8-gigabyte GPU, and a full fine-tune ran out of memory — so I could only fine-tune
the model's decision head on about 390 examples.

Even so, the fine-tune helped clearly and in the right direction. Accuracy went
from 0.35 to 0.47, the calibration error was cut roughly in half to 0.06 — which
is tree-level calibration — and importantly, the zero-shot model had *collapsed*
to a single action per state, and fine-tuning brought all four actions back.

So the honest verdict: the model *can* learn the structure of the policy, but at
this data and compute scale it isn't competitive with the trees. I'm explicitly
**not** claiming that's its ceiling — a bigger GPU and more data are the untested
levers."

---

## Slide 14 — Measured cost & both dimensions (1:15)

*(Figure: two_dimensions.png)*

"Now the second axis — the one I think matters most. This is the *measured* net
cost of actually following each method's advice on a live database. Lower is
better. No-index is most expensive at 0.154, the heuristic is 0.122, and both tree
models come in lowest, around **0.112**. So the learned models beat both baselines
on real cost — meaning they win on **both** dimensions, which is this scatter plot:
accuracy on one axis, cost on the other, and the tree models sit in the best
corner.

Now, that cost gap looks small — about 0.009. But look at the components in the
table: the heuristic over-indexes, so it spends over a gigabyte of storage and 18
seconds of build time. The learned models get about ninety percent of the read
benefit for **half the storage and half the build cost**. The scalar understates
that because read is weighted most heavily — but the real engineering win is doing
nearly as well on reads at half the maintenance cost."

---

## Slide 15 — Conclusions, challenges, future work (1:15)

"To wrap up. The headline: the **classical tabular models win on both dimensions**
— accuracy *and* measured cost. The typed decision model is a credible but
not-yet-competitive alternative at this scale.

Three lessons I'll take away. One: the **label signal** was the hard part, not the
model — fixing noisy labels came from changing the workload, not from measuring
harder. Two: **always report raw components** — a nearly tied single number hid a
two-times difference in index maintenance cost. Three: **measure outcomes, not
estimates.**

Challenges along the way: noisy near-tie labels, GPU memory limits, and keeping
the measurements clean. And for future work: handling **index interactions** —
right now I score each index independently — and building a **closed-loop**
advisor that adapts as the workload drifts over time.

The one-line takeaway: *machine-learning advisors beat the rule-of-thumb heuristic
on both accuracy and real database cost.* Thank you — I'm happy to take
questions."

---

## Q&A — likely questions and quick answers

- **"Why not reinforcement learning?"** My question is a supervised comparison
  against a fixed measured reference, not an online control problem. RL is the
  natural path for the closed-loop future-work version.
- **"Isn't the 0.009 cost gap within noise?"** Partly — some per-candidate
  differences are near-ties. That's why I lean on the robust, large finding: half
  the storage and build cost, which is well outside noise.
- **"Are the labels ground truth?"** No — they're a reference policy under a
  *declared* objective. I say that explicitly; the comparison is valid because the
  same objective scores everyone.
- **"Why single-column only?"** To keep the action space tractable and every
  action reachable. Multi-column and index *interactions* are the main
  external-validity limitation and are named as future work.
- **"Why did the typed model collapse zero-shot?"** The off-the-shelf checkpoint
  wasn't tuned for this task; fine-tuning the head on our labels fixed the
  collapse and the calibration.

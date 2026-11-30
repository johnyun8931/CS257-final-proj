"""Week 6 — end-to-end real-database-outcome comparison.

The project's SECOND success dimension (the first, action accuracy, was settled
in Weeks 4-5): following each method's index recommendations, what is the
measured *net cost* on the held-out ``shifted`` mix, versus the no-index and
rule-based baselines?

How it works (differential A/B — see plans/Week 6 Plan.md):
    1. For every held-out (scenario, candidate), measure its two resulting index
       states (PRESENT / ABSENT) ONCE on a live Postgres, reusing the Week-3
       labeler (``label_candidate`` already measures both states and scores them
       with the Week-1 cost objective). Cache to CSV, checkpointed per candidate.
    2. For each method, look up the cost of the resulting state its recommended
       action produces and sum/mean it — no re-measuring per method. All methods
       are scored against the SAME measured states (fair A/B).

Needs a live Postgres 16 (pg_stat_statements preloaded, autovacuum=off) — unlike
Weeks 4-5. Reads ``data/decisions_v2.csv`` for the held-out set + method inputs.
Writes ``docs/week6-results.json``. Does NOT write the paper (deferred).

Usage:
    python scripts/compare_outcomes.py --limit 2            # quick sanity
    python scripts/compare_outcomes.py --json docs/week6-results.json
    python scripts/compare_outcomes.py --cache data/week6_state_costs.csv --score-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import generate_labels as gl  # noqa: E402  (reuse _seed_scenario_db / _set_start_state / candidate_workload)
from advisor import DATA_DIR, DOCS_DIR  # noqa: E402
from advisor.candidates import CREATE, DROP, KEEP, NO_OP, CandidateSet  # noqa: E402
from advisor.cost import COMPONENTS  # noqa: E402
from advisor.db import DBConfig, server_available  # noqa: E402
from advisor.labeler import label_candidate  # noqa: E402
from advisor.outcomes import (  # noqa: E402
    StateCost,
    aggregate,
    append_cache,
    cached_keys,
    delta_vs,
    meets_spec_criterion,
    read_cache,
)
from advisor.recommend import all_recommendations  # noqa: E402
from advisor.scenarios import ScenarioConfig, generate  # noqa: E402
from advisor.workload import Workload  # noqa: E402

DEFAULT_CSV = DATA_DIR / "decisions_v2.csv"
DEFAULT_CACHE = DATA_DIR / "week6_state_costs.csv"
DEFAULT_JSON = DOCS_DIR / "week6-results.json"
TEST_MIXES = {"shifted"}

# Representative action for each resulting state (both share the same measured
# state, so either action in the pair yields identical score/components).
_PRESENT_ACTION = CREATE
_ABSENT_ACTION = NO_OP


# --------------------------------------------------------------------------- #
# Task 1 — measure both resulting states per held-out candidate (DB-bound)
# --------------------------------------------------------------------------- #
def _held_out_scenarios(limit: int | None):
    workload = Workload.load()
    candidate_set = CandidateSet.load(workload=workload)
    scen_cfg = ScenarioConfig.load()
    base_weights = {m: {wt.template.name: wt.weight for wt in workload.mix(m)}
                    for m in scen_cfg.base_mixes}
    scenarios = [s for s in generate(scen_cfg, base_weights) if s.mix in TEST_MIXES]
    if limit is not None:
        scenarios = scenarios[:limit]
    return workload, candidate_set, scenarios


def measure_cache(
    cache_path: Path, limit: int | None, repeats: int, queries_per_pass: int
) -> None:
    """Measure PRESENT/ABSENT state costs for the held-out set, checkpointed."""
    cfg = DBConfig.from_env()
    if not server_available(cfg):
        print("ERROR: no reachable PostgreSQL server (pg_stat_statements). See .env.example.",
              file=sys.stderr)
        raise SystemExit(2)

    workload, candidate_set, scenarios = _held_out_scenarios(limit)
    done = cached_keys(cache_path)
    total = len(scenarios) * len(candidate_set.candidates)
    print(f"Held-out (shifted) scenarios: {len(scenarios)} x "
          f"{len(candidate_set.candidates)} candidates = {total} "
          f"(already cached: {len(done)})")

    for i, scenario in enumerate(scenarios, 1):
        # Skip a scenario entirely only if every candidate is already cached.
        if all((scenario.scenario_id, c.table, c.column) in done
               for c in candidate_set.candidates):
            print(f"  [{i}/{len(scenarios)}] {scenario.scenario_id} (cached, skip)")
            continue
        gl._seed_scenario_db(cfg, scenario)
        start_present = scenario.start_state == "present"
        for candidate in candidate_set.candidates:
            key = (scenario.scenario_id, candidate.table, candidate.column)
            if key in done:
                continue
            # Same per-candidate archetype workload the labels used, so Week-6
            # costs are comparable to the reference labels.
            cand_wl, cand_mix = gl.candidate_workload(workload, scenario, candidate)
            gl._set_start_state(cfg, candidate, start_present)
            label = label_candidate(
                cand_wl, cand_mix, candidate, cfg,
                start_index_exists=start_present,
                repeats=repeats, queries_per_pass=queries_per_pass,
                seed=scenario.seed,
            )
            sc = _state_cost_from_label(scenario.scenario_id, candidate, label)
            append_cache(cache_path, sc)
            done.add(key)
        print(f"  [{i}/{len(scenarios)}] {scenario.scenario_id} measured")
    print(f"Cache complete: {cache_path} ({len(done)} candidates)")


def _state_cost_from_label(scenario_id: str, candidate, label) -> StateCost:
    """Pull both resulting-state scores/components out of a CandidateLabel.

    ``label_candidate`` always measures both resulting states (every start state
    has one present-result and one absent-result action in its allowed set), so
    the outcomes dict carries both. We read whichever present/absent action is
    present in it.
    """
    outcomes = label.outcomes
    present_action = next((a for a in (CREATE, KEEP) if a in outcomes), None)
    absent_action = next((a for a in (NO_OP, DROP) if a in outcomes), None)
    if present_action is None or absent_action is None:
        raise RuntimeError(
            f"label for {candidate.table}.{candidate.column} missing a resulting "
            f"state (have {sorted(outcomes)})"
        )
    p, a = outcomes[present_action], outcomes[absent_action]
    return StateCost(
        scenario_id=scenario_id,
        table=candidate.table,
        column=candidate.column,
        present_score=p.score,
        absent_score=a.score,
        present_raw={c: p.components.as_dict()[c] for c in COMPONENTS},
        absent_raw={c: a.components.as_dict()[c] for c in COMPONENTS},
    )


# --------------------------------------------------------------------------- #
# Task 2 — score every method from the cache (DB-free)
# --------------------------------------------------------------------------- #
def score_methods(cache_path: Path, df: pd.DataFrame, *, seed: int, laya_csv: Path | None):
    costs = read_cache(cache_path)
    laya_preds = None
    if laya_csv and laya_csv.exists():
        laya_preds = pd.read_csv(laya_csv)
    recs = all_recommendations(df, seed=seed, laya_preds=laya_preds)

    # Only score candidates actually present in the cache (supports --limit).
    cached = set(costs.keys())
    outcomes = {}
    for method, rec_list in recs.items():
        scoped = [r for r in rec_list if r.key in cached]
        outcomes[method] = aggregate(method, scoped, costs)
    return outcomes


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _report(outcomes: dict, *, meta: dict) -> dict:
    no_index = outcomes["no_index"]
    rule_based = outcomes["rule_based"]
    bar = min(no_index.net_cost, rule_based.net_cost)

    print("\n" + "=" * 74)
    print("NET COST on held-out shifted mix (lower is better; mean per candidate)")
    print("=" * 74)
    print(f"{'method':<16}{'net_cost':>10}{'d no-idx':>10}{'d rule':>10}"
          f"{'meets?':>8}   actions")
    results = {"meta": meta, "bar": bar, "methods": {}}
    for method, oc in outcomes.items():
        meets = meets_spec_criterion(oc, no_index, rule_based)
        dmark = "-" if method in ("no_index", "rule_based") else ("yes" if meets else "no")
        print(f"{method:<16}{oc.net_cost:>10.4f}"
              f"{delta_vs(oc, no_index):>+10.4f}{delta_vs(oc, rule_based):>+10.4f}"
              f"{dmark:>8}   {dict(sorted(oc.action_counts.items()))}")
        results["methods"][method] = {
            "net_cost": oc.net_cost,
            "total_cost": oc.total_cost,
            "n": oc.n,
            "raw_components_total": oc.raw_totals,
            "action_counts": oc.action_counts,
            "delta_vs_no_index": delta_vs(oc, no_index),
            "delta_vs_rule_based": delta_vs(oc, rule_based),
            "meets_spec_criterion": bool(meets),
        }
    print("\nRaw component totals (read / write / storage-bytes / build-sec):")
    for method, oc in outcomes.items():
        r = oc.raw_totals
        print(f"  {method:<16} read={r['read_runtime']:.3f} "
              f"write={r['write_overhead']:.3f} "
              f"storage={r['index_storage_bytes']:.0f} "
              f"build={r['index_build_time']:.3f}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Week 6 outcome comparison.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="first N held-out scenarios")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--queries-per-pass", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0, help="model training seed")
    parser.add_argument("--laya-preds", type=Path, default=None,
                        help="optional CSV: scenario_id,table,column,predicted_action")
    parser.add_argument("--score-only", action="store_true",
                        help="skip measurement; score from an existing cache")
    args = parser.parse_args(argv)

    if not args.csv.exists():
        print(f"ERROR: dataset not found: {args.csv}", file=sys.stderr)
        return 2

    if not args.score_only:
        measure_cache(args.cache, args.limit, args.repeats, args.queries_per_pass)
    elif not args.cache.exists():
        print(f"ERROR: --score-only but no cache at {args.cache}", file=sys.stderr)
        return 2

    df = pd.read_csv(args.csv)
    outcomes = score_methods(args.cache, df, seed=args.seed, laya_csv=args.laya_preds)
    meta = {
        "dataset": args.csv.name,
        "cache": str(args.cache),
        "repeats": args.repeats,
        "queries_per_pass": args.queries_per_pass,
        "seed": args.seed,
        "n_candidates_scored": next(iter(outcomes.values())).n if outcomes else 0,
        "laya_included": "laya_finetuned" in outcomes,
    }
    results = _report(outcomes, meta=meta)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nResults written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

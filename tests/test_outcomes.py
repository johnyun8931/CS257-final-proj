"""Week 6 — DB-free logic of the real-database-outcome comparison.

Covers the action->state mapping, cache round-trip + incremental append, the
net-cost aggregation, and the spec verdict. The DB-bound measurement lives in
scripts/compare_outcomes.py and is exercised by a @pytest.mark.db test there.
"""

from __future__ import annotations

import pytest

from advisor.candidates import CREATE, DROP, KEEP, NO_OP
from advisor.outcomes import (
    ABSENT,
    PRESENT,
    MethodOutcome,
    Recommendation,
    StateCost,
    action_state,
    aggregate,
    append_cache,
    cached_keys,
    delta_vs,
    meets_spec_criterion,
    read_cache,
    write_cache,
)


def _cost(scenario_id, table, column, present, absent) -> StateCost:
    raw_p = {"read_runtime": present, "write_overhead": 0.0,
             "index_storage_bytes": 1000.0, "index_build_time": 0.1}
    raw_a = {"read_runtime": absent, "write_overhead": 0.0,
             "index_storage_bytes": 0.0, "index_build_time": 0.0}
    return StateCost(scenario_id, table, column, present, absent, raw_p, raw_a)


# ------------------------------ action -> state ------------------------------
def test_action_state_mapping():
    assert action_state(CREATE) == PRESENT
    assert action_state(KEEP) == PRESENT
    assert action_state(NO_OP) == ABSENT
    assert action_state(DROP) == ABSENT


def test_action_state_unknown_raises():
    with pytest.raises(ValueError):
        action_state("FROB")


def test_state_cost_score_and_raw_follow_action():
    sc = _cost("s", "orders", "status", present=0.2, absent=0.5)
    assert sc.score_for(CREATE) == 0.2 and sc.score_for(KEEP) == 0.2
    assert sc.score_for(NO_OP) == 0.5 and sc.score_for(DROP) == 0.5
    assert sc.raw_for(CREATE)["index_storage_bytes"] == 1000.0
    assert sc.raw_for(DROP)["index_storage_bytes"] == 0.0


# --------------------------------- cache I/O ---------------------------------
def test_cache_roundtrip(tmp_path):
    path = tmp_path / "costs.csv"
    costs = [
        _cost("s1", "orders", "status", 0.2, 0.5),
        _cost("s1", "orders", "created_at", 0.6, 0.4),
    ]
    write_cache(path, costs)
    loaded = read_cache(path)
    assert set(loaded) == {("s1", "orders", "status"), ("s1", "orders", "created_at")}
    got = loaded[("s1", "orders", "status")]
    assert got.present_score == 0.2 and got.absent_score == 0.5
    assert got.present_raw["index_storage_bytes"] == 1000.0


def test_append_cache_writes_header_once_and_accumulates(tmp_path):
    path = tmp_path / "costs.csv"
    assert cached_keys(path) == set()                       # no file yet
    append_cache(path, _cost("s1", "orders", "status", 0.2, 0.5))
    append_cache(path, _cost("s2", "orders", "status", 0.3, 0.3))
    loaded = read_cache(path)
    assert len(loaded) == 2
    # header written exactly once -> both rows parse as data
    assert cached_keys(path) == {("s1", "orders", "status"), ("s2", "orders", "status")}


# ------------------------------- aggregation ---------------------------------
def _two_candidate_cache():
    costs = [
        _cost("s1", "orders", "status", present=0.2, absent=0.9),      # index helps a lot
        _cost("s1", "orders", "created_at", present=0.8, absent=0.3),  # index hurts
    ]
    return {c.key: c for c in costs}


def test_aggregate_always_create_vs_always_noop():
    cache = _two_candidate_cache()
    recs_create = [
        Recommendation("s1", "orders", "status", CREATE),
        Recommendation("s1", "orders", "created_at", CREATE),
    ]
    recs_noop = [
        Recommendation("s1", "orders", "status", NO_OP),
        Recommendation("s1", "orders", "created_at", NO_OP),
    ]
    oc = aggregate("always_create", recs_create, cache)
    on = aggregate("always_noop", recs_noop, cache)
    assert oc.total_cost == pytest.approx(0.2 + 0.8)
    assert on.total_cost == pytest.approx(0.9 + 0.3)
    assert oc.net_cost == pytest.approx(1.0 / 2)
    assert oc.action_counts == {CREATE: 2}


def test_aggregate_optimal_picks_cheaper_state_per_candidate():
    cache = _two_candidate_cache()
    # The cost-minimizing choice: CREATE where present is cheaper, NO-OP otherwise.
    recs = [
        Recommendation("s1", "orders", "status", CREATE),     # present 0.2 < absent 0.9
        Recommendation("s1", "orders", "created_at", NO_OP),  # absent 0.3 < present 0.8
    ]
    oc = aggregate("optimal", recs, cache)
    assert oc.total_cost == pytest.approx(0.2 + 0.3)
    # Cheaper than either all-create or all-noop.
    assert oc.total_cost < 1.0 and oc.total_cost < 1.2


def test_aggregate_missing_cache_key_raises():
    cache = _two_candidate_cache()
    with pytest.raises(KeyError):
        aggregate("x", [Recommendation("sX", "orders", "status", CREATE)], cache)


def test_raw_totals_sum_components():
    cache = _two_candidate_cache()
    recs = [
        Recommendation("s1", "orders", "status", CREATE),     # present raw: storage 1000, build 0.1
        Recommendation("s1", "orders", "created_at", NO_OP),  # absent raw: storage 0, build 0
    ]
    oc = aggregate("x", recs, cache)
    assert oc.raw_totals["index_storage_bytes"] == pytest.approx(1000.0)
    assert oc.raw_totals["index_build_time"] == pytest.approx(0.1)


# --------------------------------- verdict -----------------------------------
def _outcome(method, net) -> MethodOutcome:
    return MethodOutcome(method, n=10, net_cost=net, total_cost=net * 10,
                         raw_totals={}, action_counts={})


def test_meets_spec_criterion_uses_better_of_two_references():
    no_index = _outcome("no_index", 0.60)
    rule_based = _outcome("rule_based", 0.50)      # the better (lower) bar
    good = _outcome("rf", 0.45)
    bad = _outcome("bad", 0.55)
    assert meets_spec_criterion(good, no_index, rule_based) is True
    assert meets_spec_criterion(bad, no_index, rule_based) is False      # 0.55 > 0.50


def test_delta_vs_sign():
    a = _outcome("a", 0.4)
    b = _outcome("b", 0.5)
    assert delta_vs(a, b) == pytest.approx(-0.1)    # a cheaper than b
    assert delta_vs(b, a) == pytest.approx(0.1)

"""Week 6 — orchestration tests for the outcome comparison.

The DB-free scoring path is tested on a synthetic cache (runs everywhere).
A tiny end-to-end measurement is @pytest.mark.db (skips without Postgres).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from advisor import DATA_DIR
from advisor.candidates import CandidateSet
from advisor.outcomes import StateCost, read_cache, write_cache
from advisor.workload import Workload

# Load the script module by path (scripts/ is not an importable package).
_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_outcomes.py"
_spec = importlib.util.spec_from_file_location("compare_outcomes", _SCRIPT)
compare_outcomes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_outcomes)

CSV = DATA_DIR / "decisions_v2.csv"
pytestmark_csv = pytest.mark.skipif(not CSV.exists(), reason="v2 dataset not present")


def _synthetic_cache_for(test_df) -> dict:
    """A StateCost for every held-out candidate (present cheaper than absent)."""
    costs = []
    for _, r in test_df.iterrows():
        costs.append(StateCost(
            scenario_id=str(r["scenario_id"]), table=str(r["table"]), column=str(r["column"]),
            present_score=0.3, absent_score=0.6,
            present_raw={"read_runtime": 0.1, "write_overhead": 0.0,
                         "index_storage_bytes": 1000.0, "index_build_time": 0.05},
            absent_raw={"read_runtime": 0.3, "write_overhead": 0.0,
                        "index_storage_bytes": 0.0, "index_build_time": 0.0},
        ))
    return {c.key: c for c in costs}


@pytestmark_csv
def test_score_methods_all_present_and_wellformed(tmp_path):
    df = pd.read_csv(CSV)
    from advisor.models import split_frames
    _, test_df = split_frames(df)

    cache_path = tmp_path / "cache.csv"
    write_cache(cache_path, list(_synthetic_cache_for(test_df).values()))

    outcomes = compare_outcomes.score_methods(cache_path, df, seed=0, laya_csv=None)
    # Four runnable methods, no Laya (no predictions file).
    assert set(outcomes) == {"no_index", "rule_based", "random_forest", "xgboost"}
    for oc in outcomes.values():
        assert oc.n == len(test_df)
        assert oc.net_cost == pytest.approx(oc.total_cost / oc.n)
        # net cost is bounded by the two synthetic state costs.
        assert 0.3 <= oc.net_cost <= 0.6


@pytestmark_csv
def test_laya_included_when_predictions_supplied(tmp_path):
    df = pd.read_csv(CSV)
    from advisor.models import split_frames
    _, test_df = split_frames(df)

    # Fabricate a Laya predictions file: NO-OP everywhere (legal for absent rows,
    # illegal for present — but recommend.py trusts the file; here we just check
    # the method is wired in and scored).
    preds = test_df[["scenario_id", "table", "column"]].copy()
    preds["predicted_action"] = test_df["reference_action"].to_numpy()  # reuse real labels
    preds_path = tmp_path / "laya.csv"
    preds.to_csv(preds_path, index=False)

    cache_path = tmp_path / "cache.csv"
    write_cache(cache_path, list(_synthetic_cache_for(test_df).values()))

    outcomes = compare_outcomes.score_methods(cache_path, df, seed=0, laya_csv=preds_path)
    assert "laya_finetuned" in outcomes
    assert outcomes["laya_finetuned"].n == len(test_df)


@pytestmark_csv
def test_state_cost_from_label_reads_both_states():
    """_state_cost_from_label pulls present+absent out of a minimal fake label."""
    from advisor.candidates import CREATE, NO_OP, Candidate
    from advisor.cost import CostComponents
    from advisor.labeler import ActionOutcome, CandidateLabel

    def _oc(action, score, present):
        return ActionOutcome(
            action=action,
            components=CostComponents(read_runtime=score, write_overhead=0.0,
                                      index_storage_bytes=0.0, index_build_time=0.0),
            score=score, score_spread=0.0, index_present_after=present,
        )

    label = CandidateLabel(
        table="orders", column="status", start_index_exists=False,
        allowed_actions=(CREATE, NO_OP), reference_action=CREATE, confident=True,
        probabilities={CREATE: 1.0, NO_OP: 0.0},
        outcomes={CREATE: _oc(CREATE, 0.2, True), NO_OP: _oc(NO_OP, 0.7, False)},
        benefit_delta=0.5, confidence=0.9,
    )
    sc = compare_outcomes._state_cost_from_label("s1", Candidate("orders", "status"), label)
    assert sc.present_score == 0.2 and sc.absent_score == 0.7


# ------------------------------ DB-backed ------------------------------------
@pytest.mark.db
def test_measure_cache_tiny_slice(tmp_path):
    """One held-out scenario end-to-end: both state costs measured + cached."""
    from advisor.db import DBConfig, server_available

    cfg = DBConfig.from_env()
    if not server_available(cfg):
        pytest.skip("no reachable PostgreSQL server")

    cache_path = tmp_path / "cache.csv"
    # scale is fixed by the scenario config; a single scenario keeps it short.
    compare_outcomes.measure_cache(cache_path, limit=1, repeats=2, queries_per_pass=10)

    costs = read_cache(cache_path)
    assert len(costs) >= 1
    n_candidates = len(CandidateSet.load(workload=Workload.load()).candidates)
    assert len(costs) == n_candidates          # one scenario x all candidates
    for sc in costs.values():
        assert sc.present_score == sc.present_score  # finite (not NaN)
        assert sc.absent_score == sc.absent_score

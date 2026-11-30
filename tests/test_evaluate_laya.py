"""Smoke test for scripts/evaluate_laya.py (Week 5).

Guarded: needs ``laya`` + weights, so it skips without the optional dep (same
as the DB tests). Runs the script on a tiny ``--limit`` slice and asserts a
well-formed results dict with all four actions in the confusion labels.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

HAS_LAYA = importlib.util.find_spec("laya") is not None


@pytest.mark.skipif(not HAS_LAYA, reason="laya not installed")
def test_evaluate_laya_smoke(tmp_path):
    from advisor import DATA_DIR

    jsonl = DATA_DIR / "decisions_v2.jsonl"
    if not jsonl.exists():
        pytest.skip("v2 dataset not present")

    import evaluate_laya

    out = tmp_path / "week5-smoke.json"
    rc = evaluate_laya.main(
        ["--limit", "8", "--json", str(out), "--method", "laya_smoke"]
    )
    assert rc == 0
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    entry = data["methods"]["laya_smoke"]
    assert set(entry["confusion"]["labels"]) == {"CREATE", "NO-OP", "KEEP", "DROP"}
    assert 0.0 <= entry["macro_f1"] <= 1.0
    assert "meta" in entry and entry["meta"]["point_estimate"] is True

"""Task 4 — workload: frequency sums, read/write ratio, runnable SQL (EXPLAIN)."""

from __future__ import annotations

import math
import random

import pytest

from advisor.workload import READ, WRITE, Workload, explain_ok, template_writes_column


@pytest.fixture(scope="module")
def workload() -> Workload:
    return Workload.load()


def test_two_named_mixes(workload):
    assert set(workload.mix_names) == {"baseline", "shifted"}


def test_frequencies_normalize_to_one(workload):
    for name in workload.mix_names:
        total = sum(wt.weight for wt in workload.mix(name))
        assert math.isclose(total, 1.0, rel_tol=1e-9)


def test_baseline_is_80_20(workload):
    read_frac, write_frac = workload.read_write_ratio("baseline")
    assert math.isclose(read_frac, 0.80, abs_tol=1e-9)
    assert math.isclose(write_frac, 0.20, abs_tol=1e-9)


def test_shifted_mix_differs_from_baseline(workload):
    assert workload.read_write_ratio("shifted") != workload.read_write_ratio("baseline")


def test_every_template_has_read_or_write_kind(workload):
    for tmpl in workload.templates.values():
        assert tmpl.kind in (READ, WRITE)


def test_generate_instance_fills_all_params(workload):
    rng = random.Random(0)
    for name, tmpl in workload.templates.items():
        params = workload.generate_instance(name, rng)
        assert set(params) == set(tmpl.params), f"template {name} params mismatch"


def test_int_offset_is_derived_from_base(workload):
    rng = random.Random(1)
    params = workload.generate_instance("read_group_orders_by_customer", rng)
    assert params["hi"] == params["lo"] + 1000


@pytest.mark.db
def test_every_template_explains_ok(workload, test_db):
    """Every rendered template must EXPLAIN cleanly against the seeded schema."""
    from advisor import schema_loader

    schema_loader.apply_schema(test_db)
    schema_loader.seed_data(test_db, scale=0.001)
    rng = random.Random(42)
    for name in workload.templates:
        assert explain_ok(workload, name, test_db, rng=rng)


def test_template_writes_column_detection(workload):
    # INSERT into orders touches every orders column (and its indexes).
    ins = workload.templates["write_insert_order"]
    assert template_writes_column(ins, "orders", "customer_id") is True
    assert template_writes_column(ins, "orders", "status") is True
    # UPDATE orders SET status writes status, NOT customer_id.
    upd = workload.templates["write_update_order_status"]
    assert template_writes_column(upd, "orders", "status") is True
    assert template_writes_column(upd, "orders", "customer_id") is False
    # A read never writes.
    rd = workload.templates["read_orders_by_status"]
    assert template_writes_column(rd, "orders", "status") is False


def test_column_write_rate_distinguishes_columns(workload):
    # In the baseline mix, orders.customer_id is written only by inserts, while
    # orders.status is written by both inserts and the status UPDATE. So the
    # column_write_rate for status must be >= that for customer_id, and both
    # must be <= the overall write fraction.
    _read, write_frac = workload.read_write_ratio("baseline")
    cust = workload.column_write_rate("baseline", "orders", "customer_id")
    status = workload.column_write_rate("baseline", "orders", "status")
    assert 0.0 <= cust <= write_frac + 1e-9
    assert 0.0 <= status <= write_frac + 1e-9
    assert status >= cust  # status is written by more templates than customer_id

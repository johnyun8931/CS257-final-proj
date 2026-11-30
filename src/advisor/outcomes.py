"""Week 6 — real-database-outcome comparison (DB-free logic).

The experiment spec's second success dimension: following a method's index
recommendations, what is the measured *net cost* on the held-out mix, versus the
no-index and rule-based baselines?

Key idea (differential A/B, see the Week-6 plan): for a single-column candidate
every action lands the index in one of two resulting states — PRESENT
(CREATE / KEEP) or ABSENT (NO-OP / DROP). So the measured cost of "method M
recommends action A for candidate C" is just the cost of the resulting state A
produces. We therefore **measure each candidate's two resulting states once**
(the expensive, DB-bound step lives in ``scripts/compare_outcomes.py`` reusing
``advisor.labeler``), cache them, and then score **every** method as a cheap
lookup-and-sum over its recommended actions.

This module holds only the pure, DB-free logic so it is fully unit-testable
without Postgres:

    * action -> resulting state (PRESENT / ABSENT),
    * the cached per-candidate state costs (``StateCost``) and their CSV I/O,
    * net-cost aggregation of a method's per-candidate recommendations,
    * the spec verdict (net cost no worse than the better of {no-index,
      rule-based}).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .candidates import CREATE, DROP, KEEP, NO_OP

# Resulting index state an action lands the candidate in.
PRESENT = "present"
ABSENT = "absent"

_ACTION_STATE = {CREATE: PRESENT, KEEP: PRESENT, NO_OP: ABSENT, DROP: ABSENT}

# Raw cost components carried per resulting state (same names as advisor.cost).
_COMPONENTS = ("read_runtime", "write_overhead", "index_storage_bytes", "index_build_time")


def action_state(action: str) -> str:
    """Resulting index state for ``action`` (PRESENT or ABSENT)."""
    try:
        return _ACTION_STATE[action]
    except KeyError:
        raise ValueError(f"unknown action {action!r}") from None


# --------------------------------------------------------------------------- #
# Cached per-candidate measured state costs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class StateCost:
    """Measured cost of a candidate's PRESENT and ABSENT resulting states.

    ``present`` / ``absent`` are the scalar cost-score values; the ``*_raw``
    dicts carry the four raw components so a read/write/storage/build trade-off
    is never hidden behind the scalar.
    """

    scenario_id: str
    table: str
    column: str
    present_score: float
    absent_score: float
    present_raw: dict[str, float]
    absent_raw: dict[str, float]

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.scenario_id, self.table, self.column)

    def score_for(self, action: str) -> float:
        return self.present_score if action_state(action) == PRESENT else self.absent_score

    def raw_for(self, action: str) -> dict[str, float]:
        return self.present_raw if action_state(action) == PRESENT else self.absent_raw


_CACHE_FIELDS = (
    ["scenario_id", "table", "column", "present_score", "absent_score"]
    + [f"present_{c}" for c in _COMPONENTS]
    + [f"absent_{c}" for c in _COMPONENTS]
)


def write_cache(path: Path, costs: list[StateCost]) -> None:
    """Write state costs to CSV (atomic-enough: full rewrite)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CACHE_FIELDS)
        w.writeheader()
        for c in costs:
            w.writerow(_cost_to_row(c))


def append_cache(path: Path, cost: StateCost) -> None:
    """Append a single state cost, writing the header if the file is new.

    Used for incremental checkpointing during the long DB-bound run so a crash
    mid-run does not lose completed scenarios.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CACHE_FIELDS)
        if new:
            w.writeheader()
        w.writerow(_cost_to_row(cost))


def _cost_to_row(c: StateCost) -> dict[str, object]:
    row: dict[str, object] = {
        "scenario_id": c.scenario_id,
        "table": c.table,
        "column": c.column,
        "present_score": c.present_score,
        "absent_score": c.absent_score,
    }
    for comp in _COMPONENTS:
        row[f"present_{comp}"] = c.present_raw[comp]
        row[f"absent_{comp}"] = c.absent_raw[comp]
    return row


def read_cache(path: Path) -> dict[tuple[str, str, str], StateCost]:
    """Load cached state costs keyed by (scenario_id, table, column)."""
    out: dict[tuple[str, str, str], StateCost] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            c = StateCost(
                scenario_id=r["scenario_id"],
                table=r["table"],
                column=r["column"],
                present_score=float(r["present_score"]),
                absent_score=float(r["absent_score"]),
                present_raw={comp: float(r[f"present_{comp}"]) for comp in _COMPONENTS},
                absent_raw={comp: float(r[f"absent_{comp}"]) for comp in _COMPONENTS},
            )
            out[c.key] = c
    return out


def cached_keys(path: Path) -> set[tuple[str, str, str]]:
    """Keys already present in the cache file (empty set if no file)."""
    if not path.exists():
        return set()
    return set(read_cache(path).keys())


# --------------------------------------------------------------------------- #
# Net-cost aggregation of a method's recommendations
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MethodOutcome:
    """A method's realized cost over the held-out candidates."""

    method: str
    n: int                              # candidates scored
    net_cost: float                     # mean per-candidate cost score
    total_cost: float                   # sum of per-candidate cost scores
    raw_totals: dict[str, float]        # summed raw components
    action_counts: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        counts = ", ".join(f"{a}={n}" for a, n in sorted(self.action_counts.items()))
        return (f"{self.method}: net_cost={self.net_cost:.4f} "
                f"(total={self.total_cost:.3f}, n={self.n})  [{counts}]")


@dataclass(frozen=True)
class Recommendation:
    """One method's chosen action for one held-out candidate."""

    scenario_id: str
    table: str
    column: str
    action: str

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.scenario_id, self.table, self.column)


def aggregate(
    method: str,
    recommendations: list[Recommendation],
    costs: dict[tuple[str, str, str], StateCost],
) -> MethodOutcome:
    """Sum/mean the measured cost of a method's recommended resulting states.

    Every recommendation must have a cached ``StateCost``; a missing key is an
    error (the cache must cover the held-out set), not a silently dropped row.
    """
    total = 0.0
    raw_totals = {c: 0.0 for c in _COMPONENTS}
    counts: dict[str, int] = {}
    for rec in recommendations:
        sc = costs.get(rec.key)
        if sc is None:
            raise KeyError(f"no cached state cost for {rec.key} (method {method})")
        total += sc.score_for(rec.action)
        raw = sc.raw_for(rec.action)
        for comp in _COMPONENTS:
            raw_totals[comp] += raw[comp]
        counts[rec.action] = counts.get(rec.action, 0) + 1
    n = len(recommendations)
    net = total / n if n else 0.0
    return MethodOutcome(method, n, net, total, raw_totals, counts)


def meets_spec_criterion(
    outcome: MethodOutcome,
    no_index: MethodOutcome,
    rule_based: MethodOutcome,
    *,
    tol: float = 0.0,
) -> bool:
    """Spec's 2nd 'good result' criterion: net cost no worse than the BETTER
    (lower) of {no-index, rule-based}, within ``tol``.
    """
    bar = min(no_index.net_cost, rule_based.net_cost)
    return outcome.net_cost <= bar + tol


def delta_vs(outcome: MethodOutcome, reference: MethodOutcome) -> float:
    """Signed net-cost difference (negative == cheaper than the reference)."""
    return outcome.net_cost - reference.net_cost

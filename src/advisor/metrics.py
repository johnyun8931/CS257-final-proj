"""Evaluation metrics for the advisor comparison (Week 4).

The success criteria in ``docs/experiment-spec.md`` name three accuracy
measures, all computed here against the reference action:

    * **macro-F1** over the four actions (primary accuracy metric).
    * **per-action precision / recall** (exposes class imbalance / which action
      a method gets wrong).
    * **probability calibration** — whether a method's reported confidence
      tracks correctness. We report the multiclass Brier score (mean squared
      error between the one-hot truth and the predicted probability vector,
      lower is better) and expected calibration error (ECE) on the probability
      of the predicted action.

Every metric is reported against ``reference_action`` — a reference policy under
a declared cost objective, not ground truth (see the experiment spec).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support

from .models import ACTIONS


@dataclass(frozen=True)
class PerAction:
    action: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class Evaluation:
    """All reported metrics for one method on one evaluation set."""

    method: str
    macro_f1: float
    accuracy: float
    per_action: list[PerAction]
    brier: float
    ece: float
    confusion: np.ndarray = field(default=None, repr=False)

    def summary(self) -> str:
        lines = [
            f"{self.method}: macro-F1={self.macro_f1:.3f}  "
            f"accuracy={self.accuracy:.3f}  Brier={self.brier:.3f}  ECE={self.ece:.3f}",
        ]
        for pa in self.per_action:
            lines.append(
                f"    {pa.action:<7} P={pa.precision:.3f} R={pa.recall:.3f} "
                f"F1={pa.f1:.3f}  n={pa.support}"
            )
        return "\n".join(lines)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro-averaged F1 over the four actions (zero_division=0)."""
    return float(
        f1_score(y_true, y_pred, labels=list(ACTIONS), average="macro", zero_division=0)
    )


def brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Multiclass Brier score: mean ||onehot(y) - proba||^2 over rows.

    ``proba`` columns are in ``ACTIONS`` order. Range [0, 2]; lower is better.
    """
    y_true = np.asarray(y_true)
    onehot = np.zeros_like(proba, dtype=float)
    for i, a in enumerate(ACTIONS):
        onehot[y_true == a, i] = 1.0
    return float(np.mean(np.sum((onehot - proba) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray, y_pred: np.ndarray, confidence: np.ndarray, *, bins: int = 10
) -> float:
    """ECE on the predicted-action confidence.

    Bin rows by the model's confidence in its chosen action, then measure the
    gap between mean confidence and empirical accuracy in each bin, weighted by
    bin population. 0 is perfectly calibrated.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    confidence = np.asarray(confidence, dtype=float)
    correct = (y_true == y_pred).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(confidence)
    if n == 0:
        return 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=False)):
        # Bins are (lo, hi]; the first bin also includes confidence == lo so no
        # row is dropped.
        in_bin = (confidence > lo) & (confidence <= hi)
        if i == 0:
            in_bin |= confidence <= lo
        count = int(in_bin.sum())
        if count == 0:
            continue
        gap = abs(correct[in_bin].mean() - confidence[in_bin].mean())
        ece += (count / n) * gap
    return float(ece)


def evaluate(
    method: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray | None = None,
) -> Evaluation:
    """Compute the full metric bundle for one method.

    ``y_true`` / ``y_pred`` are action strings. ``proba`` (optional) is the
    masked per-action probability matrix in ``ACTIONS`` order; when omitted the
    calibration metrics are reported as NaN (e.g. for the no-index baseline,
    which has no probabilities).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(ACTIONS)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_action = [
        PerAction(labels[i], float(precision[i]), float(recall[i]), float(f1[i]), int(support[i]))
        for i in range(len(labels))
    ]
    macro = float(np.mean(f1))
    accuracy = float((y_true == y_pred).mean())

    if proba is not None:
        brier = brier_score(y_true, proba)
        confidence = proba.max(axis=1)
        ece = expected_calibration_error(y_true, y_pred, confidence)
    else:
        brier = float("nan")
        ece = float("nan")

    confusion = _confusion(y_true, y_pred, labels)
    return Evaluation(method, macro, accuracy, per_action, brier, ece, confusion)


def _confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> np.ndarray:
    idx = {a: i for i, a in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred, strict=False):
        m[idx[t], idx[p]] += 1
    return m

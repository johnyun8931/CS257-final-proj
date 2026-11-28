"""Classical learned advisors — Random Forest and gradient-boosted trees.

Week 4. These are the learned tabular baselines that Laya (Week 5) is compared
against. Both consume the SAME decision-state features the rest of the pipeline
uses (``advisor.state.FEATURE_FIELDS``), predict the reference action
(CREATE / KEEP / DROP / NO-OP), and emit per-action probabilities.

Three design decisions, each made deliberately and documented here because the
HANDOFF asks for them to be decided and recorded:

1. **Feature set = the 11 decision-state features, nothing else.** We train on
   exactly ``advisor.state.FEATURE_FIELDS`` so the tabular model sees the same
   state the Laya view sees (no drift). Pure identifiers (``scenario_id``,
   ``table``, ``column``) are dropped: they are row keys, not decision signal,
   and one-hot-encoding ``table``/``column`` would let a tree memorize which
   physical column tends to get which action rather than learning from the
   workload/cost features. ``index_exists`` is kept (it is the legality signal).
   ``archetype`` and ``start_state`` are NOT used as features: ``start_state``
   is already captured by ``index_exists``, and ``archetype`` is a
   dataset-construction knob that a real advisor does not observe at decision
   time — feeding it in would leak the label-generation regime.

2. **Legal-action masking at inference.** The action set is state-conditioned:
   an absent index admits only {CREATE, NO-OP}, a present one only {KEEP, DROP}
   (``advisor.candidates``). The model is trained on all four classes, but at
   prediction time we zero out the probability of actions that are illegal for
   the row's ``index_exists`` and renormalize, then take the argmax. This
   mirrors how the rule-based baseline and the Laya ``choice`` question (whose
   ``criteria`` are exactly the allowed actions) operate, so every method is
   judged on the same legal choice. ``predict`` is masked by default;
   ``predict(..., mask=False)`` exposes the raw head for diagnostics.

3. **Train with ``sample_weight`` = confidence.** Only ~304/864 labels are
   confident; the rest are measured near-ties. Passing the per-row confidence as
   the sample weight makes the model learn most from decisive decisions instead
   of memorizing coin-flips, as the dataset-v2 findings prescribe.

The module is DB-independent: it reads the committed CSV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .candidates import ABSENT_ACTIONS, CREATE, DROP, KEEP, NO_OP, PRESENT_ACTIONS
from .state import FEATURE_FIELDS

# Canonical class order used everywhere (probability columns, confusion matrix).
ACTIONS: tuple[str, ...] = (CREATE, NO_OP, KEEP, DROP)

# Columns the models consume. Identical to the decision-state feature fields so
# the tabular view cannot drift from the Laya view.
FEATURE_COLUMNS: tuple[str, ...] = FEATURE_FIELDS

LABEL_COLUMN = "reference_action"
WEIGHT_COLUMN = "sample_weight"
SPLIT_COLUMN = "split"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Dataset:
    """A feature matrix / label vector / weight vector, with legality info."""

    X: pd.DataFrame
    y: np.ndarray                 # integer-encoded labels (index into ACTIONS)
    weight: np.ndarray
    index_exists: np.ndarray      # bool per row, drives legal-action masking

    def __len__(self) -> int:
        return len(self.y)


def encode_labels(actions: pd.Series) -> np.ndarray:
    """Map action strings to their index in ``ACTIONS``."""
    lookup = {a: i for i, a in enumerate(ACTIONS)}
    return actions.map(lookup).to_numpy()


def decode_labels(codes: np.ndarray) -> np.ndarray:
    """Inverse of :func:`encode_labels`."""
    arr = np.asarray(ACTIONS, dtype=object)
    return arr[np.asarray(codes, dtype=int)]


def to_dataset(df: pd.DataFrame) -> Dataset:
    """Build a :class:`Dataset` from labeled rows (any split)."""
    X = df[list(FEATURE_COLUMNS)].copy()
    # index_exists is the only boolean feature; trees handle it as 0/1.
    X["index_exists"] = X["index_exists"].astype(int)
    y = encode_labels(df[LABEL_COLUMN])
    weight = df[WEIGHT_COLUMN].to_numpy(dtype=float)
    index_exists = df["index_exists"].astype(bool).to_numpy()
    return Dataset(X=X, y=y, weight=weight, index_exists=index_exists)


def load_dataset(csv_path) -> pd.DataFrame:
    """Read the committed decisions CSV into a DataFrame (no filtering)."""
    return pd.read_csv(csv_path)


def split_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train_df, test_df) using the committed ``split`` column.

    The holdout is **by workload mix** (``split==test`` is the ``shifted`` mix).
    We deliberately do NOT random-split: a random split would leak workload
    structure across train and test and inflate the score.
    """
    train = df[df[SPLIT_COLUMN] == "train"].reset_index(drop=True)
    test = df[df[SPLIT_COLUMN] == "test"].reset_index(drop=True)
    return train, test


# --------------------------------------------------------------------------- #
# Legal-action masking
# --------------------------------------------------------------------------- #
# Precomputed boolean legality mask over ACTIONS for each state.
_ABSENT_MASK = np.array([a in ABSENT_ACTIONS for a in ACTIONS], dtype=bool)
_PRESENT_MASK = np.array([a in PRESENT_ACTIONS for a in ACTIONS], dtype=bool)


def legal_mask(index_exists: np.ndarray) -> np.ndarray:
    """Boolean (n_rows, 4) mask of actions legal for each row's index state."""
    index_exists = np.asarray(index_exists, dtype=bool)
    mask = np.where(index_exists[:, None], _PRESENT_MASK[None, :], _ABSENT_MASK[None, :])
    return mask


def apply_mask(proba: np.ndarray, index_exists: np.ndarray) -> np.ndarray:
    """Zero out illegal-action probabilities and renormalize per row.

    If a row's legal probabilities sum to zero (the model put all mass on the
    illegal actions), fall back to a uniform distribution over the legal set so
    the row still yields a legal prediction rather than a divide-by-zero.
    """
    proba = np.asarray(proba, dtype=float).copy()
    mask = legal_mask(index_exists)
    proba[~mask] = 0.0
    row_sums = proba.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] == 0.0
    if zero_rows.any():
        uniform = mask.astype(float)
        uniform /= uniform.sum(axis=1, keepdims=True)
        proba[zero_rows] = uniform[zero_rows]
        row_sums = proba.sum(axis=1, keepdims=True)
    return proba / row_sums


# --------------------------------------------------------------------------- #
# Advisor wrapper
# --------------------------------------------------------------------------- #
class ClassicalAdvisor:
    """A trained tabular classifier with legal-action masking.

    Wraps a scikit-learn-style estimator (``RandomForestClassifier`` or
    ``XGBClassifier``). The estimator is trained on all four classes; this
    wrapper restores calibrated, class-aligned probability columns in the
    canonical ``ACTIONS`` order and applies legality masking at predict time.
    """

    def __init__(self, name: str, estimator):
        self.name = name
        self.estimator = estimator
        self._fitted = False

    def fit(self, data: Dataset) -> ClassicalAdvisor:
        self.estimator.fit(data.X, data.y, sample_weight=data.weight)
        self._fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Raw per-action probabilities aligned to ``ACTIONS`` (no masking).

        Classes absent from the training fold are filled with zero-probability
        columns so the output is always (n_rows, 4) in ``ACTIONS`` order.
        """
        if not self._fitted:
            raise RuntimeError(f"{self.name} is not fitted")
        raw = self.estimator.predict_proba(X)
        out = np.zeros((len(X), len(ACTIONS)), dtype=float)
        for col, cls in enumerate(self.estimator.classes_):
            out[:, int(cls)] = raw[:, col]
        return out

    def predict(
        self, X: pd.DataFrame, index_exists: np.ndarray, *, mask: bool = True
    ) -> np.ndarray:
        """Predicted action strings. Masked to legal actions by default."""
        proba = self.predict_proba(X)
        if mask:
            proba = apply_mask(proba, index_exists)
        return decode_labels(proba.argmax(axis=1))


# --------------------------------------------------------------------------- #
# Model factories (deps pinned in pyproject.toml)
# --------------------------------------------------------------------------- #
def make_random_forest(seed: int = 0) -> ClassicalAdvisor:
    """Random Forest advisor.

    ``class_weight="balanced_subsample"`` offsets the action-count imbalance
    (NO-OP 283 vs CREATE 149) on top of the per-sample confidence weights.
    """
    est = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    return ClassicalAdvisor("random_forest", est)


def make_xgboost(seed: int = 0) -> ClassicalAdvisor:
    """Gradient-boosted-tree advisor (XGBoost)."""
    est = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=len(ACTIONS),
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    return ClassicalAdvisor("xgboost", est)


MODEL_FACTORIES = {
    "random_forest": make_random_forest,
    "xgboost": make_xgboost,
}

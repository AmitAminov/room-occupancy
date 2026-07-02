"""Chronological train/test splitting and model evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from room_occupancy.data import TIMESTAMP
from room_occupancy.features import build_feature_matrix
from room_occupancy.models import build_models, with_smote

CLASS_LABELS: tuple[int, ...] = (0, 1, 2, 3)
"""All occupancy classes, in order."""


@dataclass(frozen=True)
class EvaluationResult:
    """Test-set performance of a single fitted model.

    Attributes:
        name: Human-readable model name.
        macro_f1: Unweighted mean of the per-class F1 scores.
        accuracy: Plain test-set accuracy.
        per_class_f1: F1 score for each occupancy class 0-3.
        confusion: Confusion matrix with rows = true class, columns =
            predicted class, ordered ``0, 1, 2, 3``.
    """

    name: str
    macro_f1: float
    accuracy: float
    per_class_f1: dict[int, float] = field(repr=False)
    confusion: np.ndarray = field(repr=False)


def chronological_split(
    df: pd.DataFrame, test_size: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-sorted dataframe into past (train) and future (test).

    The dataset is sampled every ~30 seconds, so temporally adjacent rows
    are nearly identical. A shuffled split would place near-duplicates of
    test rows into the training set; splitting on time avoids that leakage.

    Args:
        df: Dataframe sorted by ``Timestamp`` (as returned by
            :func:`room_occupancy.data.load_dataset`).
        test_size: Fraction of rows (the most recent ones) held out for
            testing. Must be strictly between 0 and 1.

    Returns:
        ``(train_df, test_df)`` where every training timestamp precedes
        every test timestamp.

    Raises:
        ValueError: If ``test_size`` is outside ``(0, 1)`` or ``df`` is not
            sorted by timestamp.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be in (0, 1), got {test_size}")
    if not df[TIMESTAMP].is_monotonic_increasing:
        raise ValueError("Dataframe must be sorted by timestamp before splitting.")

    cut = int(round(len(df) * (1.0 - test_size)))
    train_df = df.iloc[:cut]
    test_df = df.iloc[cut:]
    return train_df, test_df


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray, name: str = "model"
) -> EvaluationResult:
    """Compute macro-F1, accuracy, per-class F1 and the confusion matrix.

    Args:
        y_true: Ground-truth occupancy counts.
        y_pred: Predicted occupancy counts.
        name: Model name recorded in the result.

    Returns:
        An :class:`EvaluationResult` with all metrics computed over the
        fixed label set ``{0, 1, 2, 3}``.
    """
    labels = list(CLASS_LABELS)
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return EvaluationResult(
        name=name,
        macro_f1=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        accuracy=float(accuracy_score(y_true, y_pred)),
        per_class_f1={label: float(score) for label, score in zip(labels, per_class, strict=True)},
        confusion=confusion_matrix(y_true, y_pred, labels=labels),
    )


def run_experiment(
    df: pd.DataFrame,
    models: dict[str, Pipeline] | None = None,
    test_size: float = 0.25,
    feature_columns: Sequence[str] | None = None,
    smote: bool = False,
    random_state: int = 42,
) -> dict[str, EvaluationResult]:
    """Train and evaluate all candidate models on a chronological split.

    Args:
        df: Time-sorted dataframe from :func:`room_occupancy.data.load_dataset`.
        models: Name-to-pipeline mapping; defaults to :func:`build_models`.
        test_size: Fraction of most-recent rows held out for testing.
        feature_columns: Predictor columns; defaults to all 16 features.
        smote: If True, apply SMOTE oversampling to the training data
            (inside the pipeline, never to the test data).
        random_state: Seed passed to model construction and SMOTE.

    Returns:
        Mapping from model name to its :class:`EvaluationResult`.
    """
    if models is None:
        models = build_models(random_state=random_state)

    train_df, test_df = chronological_split(df, test_size=test_size)
    X_train, y_train = build_feature_matrix(train_df, feature_columns)
    X_test, y_test = build_feature_matrix(test_df, feature_columns)

    results: dict[str, EvaluationResult] = {}
    for name, pipeline in models.items():
        estimator = with_smote(pipeline, random_state=random_state) if smote else pipeline
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        results[name] = evaluate_predictions(y_test, y_pred, name=name)
    return results


def results_table(results: dict[str, EvaluationResult]) -> pd.DataFrame:
    """Summarise evaluation results as a tidy dataframe.

    Args:
        results: Mapping from model name to :class:`EvaluationResult`.

    Returns:
        One row per model with macro-F1, accuracy and per-class F1 columns,
        sorted by macro-F1 (best first).
    """
    rows = [
        {
            "Model": result.name,
            "Macro F1": result.macro_f1,
            "Accuracy": result.accuracy,
            **{f"F1 (class {label})": score for label, score in result.per_class_f1.items()},
        }
        for result in results.values()
    ]
    table = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
    return table.reset_index(drop=True)

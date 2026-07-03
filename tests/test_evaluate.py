"""Tests for metric computation against hand-computed values."""

from __future__ import annotations

import numpy as np

from room_occupancy.evaluate import CLASS_LABELS, evaluate_predictions, results_table


def test_perfect_predictions_score_one() -> None:
    """Perfect predictions give macro-F1 = accuracy = 1 for every class."""
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    result = evaluate_predictions(y, y, name="perfect")
    assert result.macro_f1 == 1.0
    assert result.accuracy == 1.0
    assert all(score == 1.0 for score in result.per_class_f1.values())
    assert np.array_equal(result.confusion, 2 * np.eye(4, dtype=int))


def test_macro_f1_matches_hand_computation() -> None:
    """Macro-F1 equals the hand-derived value on a small worked example.

    y_true = [0,0,1,1,2,3], y_pred = [0,1,1,1,2,2]:
      class 0: precision 1, recall 1/2  -> F1 = 2/3
      class 1: precision 2/3, recall 1  -> F1 = 4/5
      class 2: precision 1/2, recall 1  -> F1 = 2/3
      class 3: no correct predictions   -> F1 = 0
      macro-F1 = (2/3 + 4/5 + 2/3 + 0) / 4 = 8/15
    """
    y_true = np.array([0, 0, 1, 1, 2, 3])
    y_pred = np.array([0, 1, 1, 1, 2, 2])
    result = evaluate_predictions(y_true, y_pred, name="toy")

    assert np.isclose(result.per_class_f1[0], 2 / 3)
    assert np.isclose(result.per_class_f1[1], 4 / 5)
    assert np.isclose(result.per_class_f1[2], 2 / 3)
    assert result.per_class_f1[3] == 0.0
    assert np.isclose(result.macro_f1, 8 / 15)
    assert np.isclose(result.accuracy, 4 / 6)


def test_confusion_matrix_layout() -> None:
    """Confusion matrix is 4x4 with rows = true class, columns = predicted."""
    y_true = np.array([0, 0, 1, 1, 2, 3])
    y_pred = np.array([0, 1, 1, 1, 2, 2])
    result = evaluate_predictions(y_true, y_pred, name="toy")

    expected = np.array(
        [
            [1, 1, 0, 0],
            [0, 2, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 1, 0],
        ]
    )
    assert np.array_equal(result.confusion, expected)
    assert result.confusion.sum() == len(y_true)


def test_missing_class_in_test_set_is_excluded_from_macro() -> None:
    """Classes absent from y_true are excluded from macro-F1, not scored 0.

    A class that never occurs in the test window has a guaranteed F1 of 0,
    which says nothing about the model; averaging it in would distort the
    metric. The confusion matrix still covers all four classes.
    """
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    result = evaluate_predictions(y_true, y_pred, name="partial")
    assert set(result.per_class_f1) == {0, 1}
    assert result.evaluated_labels == (0, 1)
    assert result.macro_f1 == 1.0  # perfect on every class that exists
    assert result.confusion.shape == (len(CLASS_LABELS), len(CLASS_LABELS))


def test_results_table_sorted_by_macro_f1() -> None:
    """The summary table lists models best-first with one row per model."""
    y = np.array([0, 1, 2, 3])
    good = evaluate_predictions(y, y, name="good")
    bad = evaluate_predictions(y, np.array([1, 0, 3, 2]), name="bad")
    table = results_table({"bad": bad, "good": good})

    assert list(table["Model"]) == ["good", "bad"]
    assert table.shape[0] == 2
    assert {"Macro F1", "Accuracy"} <= set(table.columns)

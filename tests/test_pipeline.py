"""End-to-end pipeline tests on a small synthetic dataset.

These tests exercise model construction, chronological splitting, fitting,
prediction and metric aggregation together, without the cost of training on
the full dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from room_occupancy.cli import build_parser
from room_occupancy.data import FEATURE_COLUMNS, TARGET, TIMESTAMP
from room_occupancy.evaluate import EvaluationResult, results_table, run_experiment
from room_occupancy.models import build_models


@pytest.fixture(scope="module")
def synthetic_df() -> pd.DataFrame:
    """Small time-sorted dataframe with learnable class structure.

    Feature values are drawn around a per-class offset so that models can
    separate the classes, and every class occurs in both halves of the
    timeline so the chronological test window covers all labels.
    """
    rng = np.random.default_rng(0)
    n = 400
    labels = np.tile([0, 1, 2, 3], n // 4)  # every class in every window
    features = rng.normal(0.0, 0.3, size=(n, len(FEATURE_COLUMNS))) + labels[:, None]
    df = pd.DataFrame(features, columns=FEATURE_COLUMNS)
    df[TARGET] = labels
    df[TIMESTAMP] = pd.date_range("2024-01-01", periods=n, freq="30s")
    return df


def test_run_experiment_returns_result_per_model(synthetic_df: pd.DataFrame) -> None:
    """The experiment yields a valid EvaluationResult for every model."""
    results = run_experiment(synthetic_df, test_size=0.25, random_state=0)
    assert set(results) == set(build_models())
    for result in results.values():
        assert isinstance(result, EvaluationResult)
        assert 0.0 <= result.macro_f1 <= 1.0
        assert 0.0 <= result.accuracy <= 1.0
        assert result.confusion.sum() == 100  # 25% of 400 rows
    table = results_table(results)
    assert len(table) == len(results)


def test_models_learn_separable_classes(synthetic_df: pd.DataFrame) -> None:
    """On clearly separable data every model beats chance by a wide margin."""
    results = run_experiment(synthetic_df, test_size=0.25, random_state=0)
    for name, result in results.items():
        assert result.macro_f1 > 0.8, f"{name} failed to learn separable data"


def test_smote_pipeline_fits_and_predicts(synthetic_df: pd.DataFrame) -> None:
    """The SMOTE variant trains end to end and keeps test size intact."""
    results = run_experiment(synthetic_df, test_size=0.25, smote=True, random_state=0)
    for result in results.values():
        assert result.confusion.sum() == 100  # SMOTE must never touch the test set


def test_cli_parser_defaults() -> None:
    """CLI defaults match the documented run command."""
    args = build_parser().parse_args([])
    assert str(args.data).replace("\\", "/") == "data/Occupancy_Estimation.csv"
    assert args.test_size == 0.25
    assert not args.smote

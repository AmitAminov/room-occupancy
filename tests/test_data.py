"""Tests for dataset loading and validation."""

from __future__ import annotations

import pandas as pd
import pytest

from room_occupancy.data import FEATURE_COLUMNS, SENSOR_GROUPS, TARGET, TIMESTAMP, load_dataset


def test_load_dataset_shape_and_columns(dataset: pd.DataFrame) -> None:
    """The loaded dataset has the documented rows, features and target."""
    assert len(dataset) == 10129
    assert list(dataset.columns) == [*FEATURE_COLUMNS, TARGET, TIMESTAMP]
    assert len(FEATURE_COLUMNS) == 16


def test_load_dataset_no_missing_values(dataset: pd.DataFrame) -> None:
    """No cell in the loaded dataset is missing."""
    assert not dataset.isna().any().any()


def test_target_labels_are_zero_to_three(dataset: pd.DataFrame) -> None:
    """The occupancy count only takes values 0-3 and covers all four classes."""
    assert set(dataset[TARGET].unique()) == {0, 1, 2, 3}


def test_timestamps_are_sorted(dataset: pd.DataFrame) -> None:
    """Rows are sorted by timestamp after loading."""
    assert dataset[TIMESTAMP].is_monotonic_increasing


def test_sensor_groups_partition_features() -> None:
    """Sensor groups exactly cover the feature columns with no overlap."""
    grouped = [column for columns in SENSOR_GROUPS.values() for column in columns]
    assert sorted(grouped) == sorted(FEATURE_COLUMNS)
    assert len(grouped) == len(set(grouped))


def test_load_dataset_missing_file_raises(tmp_path) -> None:
    """A missing file raises FileNotFoundError, not a pandas error."""
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "nope.csv")


def test_load_dataset_missing_columns_raises(tmp_path) -> None:
    """A CSV without the expected schema raises a clear ValueError."""
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing expected columns"):
        load_dataset(bad)

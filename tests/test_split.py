"""Tests for the chronological train/test split (no temporal leakage)."""

from __future__ import annotations

import pandas as pd
import pytest

from room_occupancy.data import TIMESTAMP
from room_occupancy.evaluate import chronological_split


def test_split_has_no_temporal_leakage(dataset: pd.DataFrame) -> None:
    """Every training timestamp strictly precedes every test timestamp."""
    train_df, test_df = chronological_split(dataset, test_size=0.25)
    assert train_df[TIMESTAMP].max() < test_df[TIMESTAMP].min()


def test_split_partitions_all_rows(dataset: pd.DataFrame) -> None:
    """Train and test are disjoint and together cover every row exactly once."""
    train_df, test_df = chronological_split(dataset, test_size=0.25)
    assert len(train_df) + len(test_df) == len(dataset)
    assert set(train_df.index).isdisjoint(test_df.index)


def test_split_respects_test_size(dataset: pd.DataFrame) -> None:
    """The held-out fraction matches the requested test_size within one row."""
    train_df, test_df = chronological_split(dataset, test_size=0.25)
    assert len(test_df) == pytest.approx(0.25 * len(dataset), abs=1)
    assert len(train_df) > len(test_df)


def test_split_rejects_invalid_test_size(dataset: pd.DataFrame) -> None:
    """test_size outside (0, 1) is rejected."""
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="test_size"):
            chronological_split(dataset, test_size=bad)


def test_split_rejects_unsorted_data(dataset: pd.DataFrame) -> None:
    """Splitting a shuffled dataframe raises instead of silently leaking."""
    shuffled = dataset.sample(frac=1.0, random_state=0)
    with pytest.raises(ValueError, match="sorted by timestamp"):
        chronological_split(shuffled, test_size=0.25)

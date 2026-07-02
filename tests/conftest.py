"""Shared fixtures for the test suite."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from room_occupancy.data import load_dataset

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "Occupancy_Estimation.csv"


@pytest.fixture(scope="session")
def dataset() -> pd.DataFrame:
    """Load the real dataset once per test session."""
    return load_dataset(DATA_PATH)

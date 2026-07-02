"""Feature-matrix construction helpers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from room_occupancy.data import FEATURE_COLUMNS, SENSOR_GROUPS, TARGET


def columns_for_groups(groups: Iterable[str]) -> list[str]:
    """Resolve sensor-group names to their feature columns.

    Args:
        groups: Sensor-group names; any subset of
            ``{"Temperature", "Light", "Sound", "CO2", "PIR"}``.

    Returns:
        The concatenated feature columns of the requested groups, in
        canonical dataset order.

    Raises:
        KeyError: If a group name is not a known sensor group.
    """
    columns: list[str] = []
    for group in groups:
        if group not in SENSOR_GROUPS:
            raise KeyError(
                f"Unknown sensor group {group!r}; expected one of {sorted(SENSOR_GROUPS)}"
            )
        columns.extend(SENSOR_GROUPS[group])
    return columns


def build_feature_matrix(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the predictor matrix and label vector from a dataframe.

    Args:
        df: Dataframe as returned by :func:`room_occupancy.data.load_dataset`.
        feature_columns: Columns to use as predictors. Defaults to all 16
            sensor features.

    Returns:
        A tuple ``(X, y)`` where ``X`` has shape ``(n_samples, n_features)``
        as ``float64`` and ``y`` has shape ``(n_samples,)`` as ``int64``.
    """
    if feature_columns is None:
        feature_columns = FEATURE_COLUMNS
    X = df[list(feature_columns)].to_numpy(dtype=np.float64)
    y = df[TARGET].to_numpy(dtype=np.int64)
    return X, y

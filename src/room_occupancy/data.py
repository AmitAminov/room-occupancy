"""Loading and validation of the UCI Room Occupancy Estimation dataset.

The dataset (Singh & Chaudhari, 2018, UCI id 864) contains ~10k readings
sampled roughly every 30 seconds from 7 sensor nodes in a 6m x 4.6m room:
4 temperature sensors, 4 light sensors, 4 sound sensors, 1 CO2 sensor
(value + slope) and 2 PIR motion sensors. The target is the number of
people in the room (0-3).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "Room_Occupancy_Count"
"""Name of the label column (number of people in the room, 0-3)."""

TIMESTAMP = "Timestamp"
"""Name of the parsed datetime column added by :func:`load_dataset`."""

TEMPERATURE_COLUMNS: list[str] = [f"S{i}_Temp" for i in range(1, 5)]
LIGHT_COLUMNS: list[str] = [f"S{i}_Light" for i in range(1, 5)]
SOUND_COLUMNS: list[str] = [f"S{i}_Sound" for i in range(1, 5)]
CO2_COLUMNS: list[str] = ["S5_CO2", "S5_CO2_Slope"]
PIR_COLUMNS: list[str] = ["S6_PIR", "S7_PIR"]

SENSOR_GROUPS: dict[str, list[str]] = {
    "Temperature": TEMPERATURE_COLUMNS,
    "Light": LIGHT_COLUMNS,
    "Sound": SOUND_COLUMNS,
    "CO2": CO2_COLUMNS,
    "PIR": PIR_COLUMNS,
}
"""Feature columns grouped by physical sensor modality."""

FEATURE_COLUMNS: list[str] = (
    TEMPERATURE_COLUMNS + LIGHT_COLUMNS + SOUND_COLUMNS + CO2_COLUMNS + PIR_COLUMNS
)
"""All 16 predictor columns in canonical order."""

_RAW_COLUMNS = ["Date", "Time", *FEATURE_COLUMNS, TARGET]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the occupancy dataset, parse timestamps and validate the schema.

    Args:
        path: Path to ``Occupancy_Estimation.csv`` as distributed by the
            UCI Machine Learning Repository.

    Returns:
        A dataframe sorted by time (stable sort, index reset) with all
        feature columns, the ``Room_Occupancy_Count`` target and an added
        ``Timestamp`` datetime column.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If expected columns are missing, values are missing,
            or the target contains labels outside ``{0, 1, 2, 3}``.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    missing = [column for column in _RAW_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")

    df = df[_RAW_COLUMNS].copy()
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values; expected a complete table.")

    labels = set(df[TARGET].unique())
    if not labels <= {0, 1, 2, 3}:
        raise ValueError(f"Unexpected occupancy labels: {sorted(labels)}")

    df[TIMESTAMP] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%Y/%m/%d %H:%M:%S"
    )
    df = df.drop(columns=["Date", "Time"])
    df = df.sort_values(TIMESTAMP, kind="stable").reset_index(drop=True)
    return df

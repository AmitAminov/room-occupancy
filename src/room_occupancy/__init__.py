"""Room-occupancy estimation from multivariate wireless sensor nodes.

Multiclass classification of the number of people in a room (0-3) using
temperature, light, sound, CO2 and PIR sensor readings from the UCI
"Room Occupancy Estimation" dataset (Singh & Chaudhari, 2018).
"""

from room_occupancy.data import (
    FEATURE_COLUMNS,
    SENSOR_GROUPS,
    TARGET,
    TIMESTAMP,
    load_dataset,
)
from room_occupancy.evaluate import (
    EvaluationResult,
    chronological_split,
    evaluate_predictions,
    results_table,
    run_experiment,
)
from room_occupancy.features import build_feature_matrix, columns_for_groups
from room_occupancy.models import build_models, with_smote

__version__ = "1.0.0"

__all__ = [
    "FEATURE_COLUMNS",
    "SENSOR_GROUPS",
    "TARGET",
    "TIMESTAMP",
    "EvaluationResult",
    "build_feature_matrix",
    "build_models",
    "chronological_split",
    "columns_for_groups",
    "evaluate_predictions",
    "load_dataset",
    "results_table",
    "run_experiment",
    "with_smote",
]

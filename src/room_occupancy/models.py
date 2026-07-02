"""Model definitions.

Every model is wrapped in a pipeline with a ``StandardScaler`` so that all
candidates see identically preprocessed inputs (scaling matters for QDA and
is harmless for the tree ensembles).
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Build the candidate classifiers compared in this project.

    Args:
        random_state: Seed for the stochastic models, for reproducibility.

    Returns:
        Mapping from human-readable model name to an unfitted
        scikit-learn pipeline (``StandardScaler`` + classifier).
    """
    return {
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Hist. Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(random_state=random_state),
                ),
            ]
        ),
        "QDA": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", QuadraticDiscriminantAnalysis(reg_param=1e-3)),
            ]
        ),
    }


def with_smote(pipeline: Pipeline, random_state: int = 42) -> ImbPipeline:
    """Insert SMOTE oversampling between scaling and classification.

    Oversampling is applied inside the pipeline, so it only ever sees
    training folds and cannot leak synthetic samples into evaluation data.

    Args:
        pipeline: A pipeline produced by :func:`build_models`.
        random_state: Seed for SMOTE's neighbour sampling.

    Returns:
        An imbalanced-learn pipeline: scaler -> SMOTE -> classifier.
    """
    steps = [
        ("scaler", pipeline.named_steps["scaler"]),
        ("smote", SMOTE(random_state=random_state)),
        ("classifier", pipeline.named_steps["classifier"]),
    ]
    return ImbPipeline(steps)

"""Command-line entry point: train, evaluate and plot in one run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from room_occupancy.data import load_dataset  # noqa: E402
from room_occupancy.evaluate import results_table, run_experiment  # noqa: E402
from room_occupancy.plotting import (  # noqa: E402
    apply_style,
    plot_confusion_matrix,
    plot_model_comparison,
    save_figure,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``room-occupancy`` command.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="room-occupancy",
        description=(
            "Train Random Forest, gradient boosting and QDA on the UCI room-occupancy "
            "dataset with a chronological train/test split, and report test metrics."
        ),
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/Occupancy_Estimation.csv"),
        help="Path to Occupancy_Estimation.csv (default: data/Occupancy_Estimation.csv).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.25,
        help="Fraction of most-recent rows held out for testing (default: 0.25).",
    )
    parser.add_argument(
        "--smote",
        action="store_true",
        help="Additionally report results with SMOTE oversampling of the training set.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for output figures (default: figures/).",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Optional path to also write all metrics as JSON.",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the full pipeline and print a metrics report.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (0 on success).
    """
    args = build_parser().parse_args(argv)

    df = load_dataset(args.data)
    print(f"Loaded {len(df):,} rows spanning "
          f"{df['Timestamp'].iloc[0]} to {df['Timestamp'].iloc[-1]}.")

    results = run_experiment(
        df, test_size=args.test_size, smote=False, random_state=args.seed
    )
    table = results_table(results)
    print("\n=== Chronological split, original class distribution ===")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    payload: dict[str, object] = {"chronological": _to_json(results)}

    if args.smote:
        smote_results = run_experiment(
            df, test_size=args.test_size, smote=True, random_state=args.seed
        )
        print("\n=== Chronological split, SMOTE-balanced training set ===")
        print(
            results_table(smote_results).to_string(
                index=False, float_format=lambda x: f"{x:.4f}"
            )
        )
        payload["chronological_smote"] = _to_json(smote_results)

    apply_style()
    best = max(results.values(), key=lambda result: result.macro_f1)
    for fig, name in (
        (plot_model_comparison(results), "model_comparison"),
        (plot_confusion_matrix(best), "confusion_matrix_best"),
    ):
        paths = save_figure(fig, name, args.figures_dir)
        plt.close(fig)
        print(f"\nSaved figure: {paths[0]} (+ .svg)")

    if args.metrics_json is not None:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved metrics: {args.metrics_json}")
    return 0


def _to_json(results: dict) -> dict[str, object]:
    """Convert evaluation results to a JSON-serialisable mapping.

    Args:
        results: Mapping from model name to ``EvaluationResult``.

    Returns:
        Nested dict of plain Python types.
    """
    return {
        name: {
            "macro_f1": result.macro_f1,
            "accuracy": result.accuracy,
            "per_class_f1": {str(k): v for k, v in result.per_class_f1.items()},
            "confusion_matrix": result.confusion.tolist(),
        }
        for name, result in results.items()
    }


if __name__ == "__main__":
    raise SystemExit(main())

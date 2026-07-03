"""Publication-style matplotlib figures.

All plots share one style: white background, no top/right spines, subtle
horizontal gridlines, a fixed five-colour palette, and titles that state
the takeaway rather than just naming the variables.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from room_occupancy.evaluate import CLASS_LABELS, EvaluationResult

PALETTE: list[str] = ["#0F4C5C", "#E36414", "#5F0F40", "#9A031E", "#546A7B"]
"""Project colour palette (teal, orange, plum, crimson, slate)."""


def apply_style() -> None:
    """Apply the project's matplotlib style globally.

    Sets white backgrounds, removes top/right spines, enables a subtle
    y-only grid, and registers the project palette as the colour cycle.
    """
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#D8DCDF",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "axes.prop_cycle": mpl.cycler(color=PALETTE),
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "figure.dpi": 110,
        }
    )


def save_figure(fig: plt.Figure, name: str, figures_dir: str | Path) -> list[Path]:
    """Save a figure as 300-dpi PNG and as SVG.

    Args:
        fig: The figure to save.
        name: Base file name without extension (e.g. ``"model_comparison"``).
        figures_dir: Output directory; created if missing.

    Returns:
        Paths of the two files written (PNG first, then SVG).
    """
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, dpi in (("png", 300), ("svg", None)):
        path = figures_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        paths.append(path)
    return paths


def plot_model_comparison(results: dict[str, EvaluationResult]) -> plt.Figure:
    """Bar chart of per-class F1 per model, annotated with macro-F1.

    Args:
        results: Mapping from model name to its evaluation result.

    Returns:
        The created figure.
    """
    names = list(results)
    n_classes = len(CLASS_LABELS)
    x = np.arange(len(names))
    width = 0.8 / n_classes

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, label in enumerate(CLASS_LABELS):
        scores = [results[name].per_class_f1.get(label, np.nan) for name in names]
        if all(np.isnan(score) for score in scores):
            continue  # class absent from the test window for every model
        offset = (k - (n_classes - 1) / 2) * width
        ax.bar(x + offset, scores, width=width * 0.92, color=PALETTE[k],
               label=f"{label} people")

    best = max(results.values(), key=lambda r: r.macro_f1)
    ax.set_title(
        f"{best.name} leads on the chronological test set "
        f"(macro-F1 = {best.macro_f1:.3f})"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{name}\nmacro-F1 = {results[name].macro_f1:.3f}" for name in names]
    )
    ax.set_ylabel("Test F1 score (per class)")
    ax.set_ylim(0, 1.3)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(title="True occupancy", frameon=False, ncol=len(CLASS_LABELS),
              loc="upper center")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(result: EvaluationResult, normalize: bool = True) -> plt.Figure:
    """Row-normalised confusion-matrix heatmap for one model.

    Args:
        result: Evaluation result whose confusion matrix is plotted.
        normalize: If True, normalise each row (true class) to sum to 1.

    Returns:
        The created figure.
    """
    matrix = result.confusion.astype(float)
    if normalize:
        row_sums = matrix.sum(axis=1, keepdims=True)
        shown = matrix / np.where(row_sums == 0, 1.0, row_sums)
    else:
        shown = matrix

    row_present = result.confusion.sum(axis=1) > 0
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(shown, cmap="viridis", vmin=0.0, vmax=1.0 if normalize else None)
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            if not row_present[i]:
                # Class absent from the test window: mark instead of a fake 0.
                text = "n/a" if j == 0 else "-"
                ax.text(j, i, text, ha="center", va="center", color="#9aa5ab", fontsize=10)
                continue
            value = shown[i, j]
            text = f"{value:.2f}" if normalize else f"{value:.0f}"
            colour = "white" if value < 0.6 * np.nanmax(shown) else "black"
            ax.text(j, i, text, ha="center", va="center", color=colour, fontsize=10)

    hardest = min(result.per_class_f1, key=result.per_class_f1.get)
    ax.set_title(
        f"{result.name}: errors concentrate around {hardest}-person rooms "
        f"(class F1 = {result.per_class_f1[hardest]:.2f})"
    )
    ax.set_xlabel("Predicted occupancy (people)")
    ax.set_ylabel("True occupancy (people)")
    ax.set_xticks(range(len(CLASS_LABELS)), [str(label) for label in CLASS_LABELS])
    ax.set_yticks(range(len(CLASS_LABELS)), [str(label) for label in CLASS_LABELS])
    ax.grid(False)
    label = "Fraction of true class" if normalize else "Count"
    fig.colorbar(image, ax=ax, label=label, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_split_comparison(
    chrono: dict[str, EvaluationResult], shuffled: dict[str, EvaluationResult]
) -> plt.Figure:
    """Paired bars: macro-F1 under a shuffled split vs a chronological split.

    Args:
        chrono: Results evaluated on the chronological (leakage-free) split.
        shuffled: Results for the same models on a shuffled random split.

    Returns:
        The created figure.
    """
    names = list(chrono)
    chrono_scores = np.array([chrono[name].macro_f1 for name in names])
    shuffled_scores = np.array([shuffled[name].macro_f1 for name in names])
    gap = float(np.mean(shuffled_scores - chrono_scores))

    x = np.arange(len(names))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - width / 2, shuffled_scores, width, color=PALETTE[4],
           label="Shuffled split (leaky)")
    ax.bar(x + width / 2, chrono_scores, width, color=PALETTE[1],
           label="Chronological split (honest)")
    for xi, (s, c) in enumerate(zip(shuffled_scores, chrono_scores, strict=True)):
        ax.text(xi - width / 2, s + 0.015, f"{s:.3f}", ha="center", fontsize=9.5)
        ax.text(xi + width / 2, c + 0.015, f"{c:.3f}", ha="center", fontsize=9.5)

    ax.set_title(
        f"Random splits inflate macro-F1 by {100 * gap:.0f} points on average\n"
        "— temporal leakage from 30 s sampling"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Test macro-F1")
    ax.set_ylim(0, 1.30)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def plot_ablation(
    subset_labels: Sequence[str],
    macro_f1_scores: Sequence[float],
    full_score: float,
    threshold: float = 0.95,
) -> plt.Figure:
    """Horizontal bars: macro-F1 of cumulative sensor subsets vs all sensors.

    Args:
        subset_labels: Description of each cumulative sensor subset,
            cheapest first (e.g. ``"Light"``, ``"Light + CO2"``).
        macro_f1_scores: Macro-F1 achieved by each subset, same order.
        full_score: Macro-F1 with all sensors.
        threshold: Fraction of ``full_score`` drawn as the retention line.

    Returns:
        The created figure.
    """
    y = np.arange(len(subset_labels))
    scores = np.asarray(macro_f1_scores, dtype=float)
    cutoff = threshold * full_score
    colours = [PALETTE[0] if score >= cutoff else PALETTE[4] for score in scores]

    fig, ax = plt.subplots(figsize=(7.4, 0.75 * len(subset_labels) + 2.2))
    ax.barh(y, scores, color=colours, height=0.62)
    for yi, score in zip(y, scores, strict=True):
        ax.text(score + 0.012, yi, f"{score:.3f}", va="center", fontsize=9.5)

    ax.axvline(full_score, color=PALETTE[3], linewidth=1.4, linestyle="-",
               label=f"all sensors ({full_score:.3f})")
    ax.axvline(cutoff, color=PALETTE[3], linewidth=1.2, linestyle="--",
               label=f"{threshold:.0%} of full ({cutoff:.3f})")
    # Empty headroom band above the first bar so the legend overlaps nothing
    # (the y-axis is inverted below, so the top corresponds to negative y).
    ax.set_ylim(len(subset_labels) - 0.45, -1.75)
    ax.legend(loc="upper right", fontsize=9.5, frameon=True, facecolor="white",
              edgecolor="none", framealpha=1.0)

    first_over = next(
        (label for label, score in zip(subset_labels, scores, strict=True) if score >= cutoff),
        subset_labels[-1],
    )
    ax.set_title(f"{first_over} sensors already retain {threshold:.0%} of full macro-F1")
    ax.set_yticks(y)
    ax.set_yticklabels(subset_labels)
    ax.set_xlabel("Test macro-F1 (chronological split)")
    ax.set_xlim(0, 1.1)
    ax.grid(axis="x", color="#D8DCDF", linewidth=0.7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_sensor_traces(df: pd.DataFrame, n_hours: float = 24.0) -> plt.Figure:
    """Overlay one light-sensor trace with the occupancy count over time.

    Args:
        df: Time-sorted dataframe from :func:`room_occupancy.data.load_dataset`.
        n_hours: Length of the window (from the start of the data) to show.

    Returns:
        The created figure.
    """
    from room_occupancy.data import TARGET, TIMESTAMP

    start = df[TIMESTAMP].iloc[0]
    window = df[df[TIMESTAMP] <= start + pd.Timedelta(hours=n_hours)]

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ax.plot(window[TIMESTAMP], window["S1_Light"], color=PALETTE[0],
            linewidth=1.0, label="S1 light")
    ax.set_ylabel("Light level (lux)", color=PALETTE[0])
    ax.set_xlabel("Time")

    ax2 = ax.twinx()
    ax2.step(window[TIMESTAMP], window[TARGET], color=PALETTE[1],
             linewidth=1.4, where="post", label="Occupancy")
    ax2.set_ylabel("Occupancy (people)", color=PALETTE[1])
    ax2.set_yticks(list(CLASS_LABELS))
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)

    ax.set_title("Light level tracks occupancy almost step-for-step")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig

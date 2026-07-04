"""Animated GIF of QDA replaying the held-out test evening, for the portfolio site.

The animation restages the interactive Plotly dashboard as a looping GIF: a
time cursor sweeps across ~3 hours of the chronological test split (evening
of 2018-01-10), progressively revealing two sensor traces (S2 light, PIR
motion) in the top panel and, beneath them, the ground-truth occupancy next
to QDA's streamed predictions. Frames are rendered with Kaleido and
assembled with imageio into an endlessly looping GIF.

Usage::

    python scripts/make_plotly_gif.py

Requires the ``viz`` optional dependencies (``pip install -e .[viz]``).
"""

from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from room_occupancy.data import PIR_COLUMNS, TARGET, TIMESTAMP, load_dataset
from room_occupancy.evaluate import chronological_split, evaluate_predictions
from room_occupancy.features import build_feature_matrix
from room_occupancy.models import build_models

PALETTE: list[str] = ["#0F4C5C", "#E36414", "#5F0F40", "#9A031E", "#546A7B"]
"""Project colour palette (teal, orange, plum, crimson, slate)."""

GRID_COLOR = "#D8DCDF"
FONT_FAMILY = "Arial, Helvetica, sans-serif"

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "Occupancy_Estimation.csv"
OUTPUT_PATH = REPO_ROOT / "figures" / "qda_test_replay.gif"

WIDTH, HEIGHT = 640, 400
N_SWEEP_FRAMES = 30
FRAME_DURATION_MS = 140
LAST_FRAME_HOLD_MS = 1400

WINDOW_START = pd.Timestamp("2018-01-10 15:22")
"""Start of the animated window (just before people enter the room)."""

WINDOW_END = pd.Timestamp("2018-01-10 18:43")
"""End of the animated window (well after the room has emptied)."""

PRED_OFFSET = 0.12
"""Vertical offset for the prediction dots so they ride just above the truth
step and stay visible wherever the model is right."""


def predict_test_window() -> tuple[pd.DataFrame, float]:
    """Fit QDA on the chronological training split and predict the test window.

    Returns:
        A tuple ``(window, macro_f1)`` where ``window`` is the animated slice
        of the test split with an added ``pred`` column of QDA predictions,
        and ``macro_f1`` is QDA's macro-F1 over the whole test split.
    """
    df = load_dataset(DATA_PATH)
    train_df, test_df = chronological_split(df)
    X_train, y_train = build_feature_matrix(train_df)
    X_test, y_test = build_feature_matrix(test_df)

    qda = build_models()["QDA"]
    qda.fit(X_train, y_train)
    y_pred = qda.predict(X_test)
    macro_f1 = evaluate_predictions(y_test, y_pred, name="QDA").macro_f1

    window = test_df.copy()
    window["pred"] = y_pred
    mask = (window[TIMESTAMP] >= WINDOW_START) & (window[TIMESTAMP] <= WINDOW_END)
    return window.loc[mask].reset_index(drop=True), macro_f1


def build_figure(window: pd.DataFrame, cursor: pd.Timestamp, macro_f1: float) -> go.Figure:
    """Build one animation frame: traces revealed up to the cursor time.

    Args:
        window: Test-window slice from :func:`predict_test_window`.
        cursor: Reveal frontier; only readings at or before it are drawn.
        macro_f1: QDA macro-F1 quoted in the subtitle.

    Returns:
        A styled two-row Plotly figure (sensors on top, occupancy below)
        with a vertical cursor line at ``cursor``.
    """
    shown = window[window[TIMESTAMP] <= cursor]
    pir = shown[PIR_COLUMNS].max(axis=1)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.5, 0.5],
        specs=[[{"secondary_y": True}], [{}]],
    )

    fig.add_trace(
        go.Scatter(
            x=shown[TIMESTAMP],
            y=pir,
            name="PIR motion",
            line={"width": 0, "shape": "hv"},
            fill="tozeroy",
            fillcolor="rgba(84, 106, 123, 0.20)",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=shown[TIMESTAMP],
            y=shown["S2_Light"],
            name="Light (lux)",
            line={"color": PALETTE[0], "width": 1.8},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=shown[TIMESTAMP],
            y=shown[TARGET],
            name="True occupancy",
            line={"color": PALETTE[2], "width": 3.0, "shape": "hv"},
            fill="tozeroy",
            fillcolor="rgba(95, 15, 64, 0.07)",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=shown[TIMESTAMP],
            # Dots rather than a step line: QDA flickers sample-to-sample in
            # the dark stretch and a connected line becomes an unreadable wall
            # of vertical jumps at thumbnail size.
            y=shown["pred"] + PRED_OFFSET,
            name="QDA prediction",
            mode="markers",
            marker={"color": PALETTE[1], "size": 4.5, "opacity": 0.9},
        ),
        row=2,
        col=1,
    )

    # Kaleido serialises the figure with orjson, which rejects raw pandas
    # Timestamps in layout attributes; pass ISO-8601 strings instead.
    fig.add_shape(
        type="line",
        x0=cursor.isoformat(),
        x1=cursor.isoformat(),
        xref="x2",
        y0=0,
        y1=1,
        yref="paper",
        line={"color": PALETTE[3], "width": 1.6},
    )

    fig.update_layout(
        width=WIDTH,
        height=HEIGHT,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"family": FONT_FAMILY, "size": 12, "color": "#222222"},
        title={
            "text": "<b>QDA reads the room from light + motion —<br>"
            "a dark, occupied room is what fools it</b>",
            "subtitle": {
                "text": f"Held-out test evening · QDA macro-F1 = {macro_f1:.2f}",
                "font": {"size": 11.5, "color": "#5c6870"},
            },
            "x": 0.02,
            "y": 0.975,
            "yanchor": "top",
            "font": {"size": 16.5},
        },
        legend={
            "orientation": "h",
            "x": 1.0,
            "xanchor": "right",
            "y": 1.02,
            "yanchor": "bottom",
            "font": {"size": 10.5},
            "traceorder": "reversed",
        },
        margin={"l": 52, "r": 14, "t": 96, "b": 40},
        showlegend=True,
    )

    x_axis_style = {
        "range": [WINDOW_START.isoformat(), WINDOW_END.isoformat()],
        "showgrid": False,
        "zeroline": False,
        "linecolor": "#9aa5ab",
        "ticks": "outside",
        "tickcolor": "#9aa5ab",
    }
    fig.update_xaxes(**x_axis_style, showticklabels=False, row=1, col=1)
    fig.update_xaxes(
        **x_axis_style, tickformat="%H:%M", dtick=45 * 60 * 1000, row=2, col=1
    )
    y_axis_style = {
        "showgrid": True,
        "gridcolor": GRID_COLOR,
        "gridwidth": 0.7,
        "zeroline": False,
        "title_font": {"size": 11.5},
    }
    fig.update_yaxes(
        **y_axis_style, range=[-12, 260], title_text="Light (lux)",
        secondary_y=False, row=1, col=1,
    )
    fig.update_yaxes(
        range=[0, 1.05], visible=False, showgrid=False, secondary_y=True, row=1, col=1
    )
    fig.update_yaxes(
        **y_axis_style, range=[-0.35, 3.5], title_text="People",
        tickvals=[0, 1, 2, 3], row=2, col=1,
    )
    return fig


def render_gif(window: pd.DataFrame, macro_f1: float, output_path: Path) -> Path:
    """Render sweep frames with Kaleido and assemble the looping GIF.

    Args:
        window: Test-window slice from :func:`predict_test_window`.
        macro_f1: QDA macro-F1 quoted in the subtitle.
        output_path: Destination ``.gif`` path; parent created if missing.

    Returns:
        The path of the written GIF.
    """
    cursor_grid = pd.to_datetime(
        np.linspace(
            WINDOW_START.value + (WINDOW_END - WINDOW_START).value * 0.04,
            WINDOW_END.value,
            N_SWEEP_FRAMES,
        )
    )
    frames: list[np.ndarray] = []
    for i, cursor in enumerate(cursor_grid, start=1):
        fig = build_figure(window, cursor, macro_f1)
        png = fig.to_image(format="png", width=WIDTH, height=HEIGHT, scale=1)
        frames.append(iio.imread(png, extension=".png"))
        print(f"  frame {i:>2}/{N_SWEEP_FRAMES}", flush=True)

    # Hold the fully-revealed frame before the loop restarts.
    durations = [FRAME_DURATION_MS] * (len(frames) - 1) + [LAST_FRAME_HOLD_MS]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        output_path,
        np.stack(frames),
        extension=".gif",
        duration=durations,
        loop=0,
    )
    return output_path


def main() -> None:
    """Fit QDA, render the animation and report the artifact."""
    print("Fitting QDA and predicting the test window ...")
    window, macro_f1 = predict_test_window()
    print(f"Rendering {N_SWEEP_FRAMES} frames at {WIDTH}x{HEIGHT} ...")
    path = render_gif(window, macro_f1, OUTPUT_PATH)
    size_kb = path.stat().st_size / 1024
    seconds = ((N_SWEEP_FRAMES - 1) * FRAME_DURATION_MS + LAST_FRAME_HOLD_MS) / 1000
    print(
        f"Wrote {path} ({size_kb:.0f} KB, {N_SWEEP_FRAMES} frames, ~{seconds:.1f} s loop)"
    )


if __name__ == "__main__":
    main()

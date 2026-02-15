"""
Layer × head importance heatmaps for activation patching results.

Architecture: Takes the 12×12 patching importance matrix and renders it as an
annotated heatmap where color intensity shows how much each attention head matters
for the tool-calling decision. This is the primary visual output of the experiment —
it immediately shows which heads form the "tool decision circuit."

Rendering pipeline: numpy matrix → plotly heatmap → saved as both interactive HTML
(for exploration) and static PNG (for papers/reports) via kaleido.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

from configs.experiment_config import CONFIG


def _validate_importance_matrix(matrix: np.ndarray, name: str) -> None:
    """Guard: ensure matrix is the expected 12×12 float array.

    Pre: matrix is a numpy ndarray.
    Post: raises ValueError with actionable message if shape/dtype is wrong.
    """
    if not isinstance(matrix, np.ndarray):
        raise TypeError(f"{name} must be a numpy ndarray, got {type(matrix).__name__}")
    expected = (CONFIG.model.n_layers, CONFIG.model.n_heads)
    if matrix.shape != expected:
        raise ValueError(
            f"{name} shape {matrix.shape} does not match model architecture {expected}"
        )


def _save_figure(fig: go.Figure, save_path: Path) -> None:
    """Write both .html and .png to the given stem path.

    Pre: save_path parent directory exists or can be created.
    Post: two files written — {save_path}.html and {save_path}.png.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Strip any existing suffix so callers can pass "path/name" or "path/name.html"
    stem = save_path.parent / save_path.stem

    fig.write_html(str(stem.with_suffix(".html")))
    fig.write_image(str(stem.with_suffix(".png")), scale=2)


def _build_axis_labels() -> tuple[list[str], list[str]]:
    """Consistent axis labels derived from model config."""
    heads = [f"H{h}" for h in range(CONFIG.model.n_heads)]
    layers = [f"L{l}" for l in range(CONFIG.model.n_layers)]
    return heads, layers


def plot_patching_heatmap(
    importance_matrix: np.ndarray,
    title: str,
    save_path: Path,
) -> go.Figure:
    """Render activation patching importance as a 12×12 annotated heatmap.

    Pre: importance_matrix is shape (n_layers, n_heads) with float values
         representing logit-diff change when each head is patched.
    Post: returns a plotly Figure and saves .html + .png to save_path.

    The diverging RdBu colorscale centers on zero — blue heads suppress tool
    decisions, red heads promote them.
    """
    _validate_importance_matrix(importance_matrix, "importance_matrix")

    heads, layers = _build_axis_labels()

    # Round annotations to 3 decimal places for readability
    annotations = np.round(importance_matrix, 3).astype(str)

    fig = go.Figure(data=go.Heatmap(
        z=importance_matrix,
        x=heads,
        y=layers,
        text=annotations,
        texttemplate="%{text}",
        textfont={"size": 9},
        colorscale="RdBu",
        zmid=0,  # center diverging scale at zero
        colorbar=dict(title="Logit Diff Change"),
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Attention Head",
        yaxis_title="Layer",
        yaxis=dict(autorange="reversed"),  # layer 0 at top
        width=700,
        height=650,
    )

    _save_figure(fig, save_path)
    return fig


def plot_dla_heatmap(
    dla_matrix: np.ndarray,
    title: str,
    save_path: Path,
) -> go.Figure:
    """Render direct logit attribution as a 12×12 annotated heatmap.

    Pre: dla_matrix is shape (n_layers, n_heads) with float DLA values.
    Post: returns a plotly Figure and saves .html + .png to save_path.

    Uses Viridis (sequential) rather than diverging — DLA magnitudes are
    typically all-positive after taking the projection onto the logit direction.
    """
    _validate_importance_matrix(dla_matrix, "dla_matrix")

    heads, layers = _build_axis_labels()
    annotations = np.round(dla_matrix, 3).astype(str)

    fig = go.Figure(data=go.Heatmap(
        z=dla_matrix,
        x=heads,
        y=layers,
        text=annotations,
        texttemplate="%{text}",
        textfont={"size": 9},
        colorscale="Viridis",
        colorbar=dict(title="DLA Score"),
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Attention Head",
        yaxis_title="Layer",
        yaxis=dict(autorange="reversed"),
        width=700,
        height=650,
    )

    _save_figure(fig, save_path)
    return fig


def plot_combined_importance(
    patching: np.ndarray,
    dla: np.ndarray,
    save_path: Path,
) -> go.Figure:
    """Side-by-side comparison of activation patching and DLA heatmaps.

    Pre: both matrices are shape (n_layers, n_heads).
    Post: returns a plotly Figure with two subplots and saves .html + .png.

    Placing both methods side-by-side lets us quickly see whether they agree
    on which heads matter — agreement strengthens the circuit hypothesis.
    """
    _validate_importance_matrix(patching, "patching")
    _validate_importance_matrix(dla, "dla")

    heads, layers = _build_axis_labels()

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Activation Patching", "Direct Logit Attribution"),
        horizontal_spacing=0.12,
    )

    patching_annotations = np.round(patching, 3).astype(str)
    dla_annotations = np.round(dla, 3).astype(str)

    fig.add_trace(
        go.Heatmap(
            z=patching,
            x=heads,
            y=layers,
            text=patching_annotations,
            texttemplate="%{text}",
            textfont={"size": 8},
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="Logit Diff", x=0.44, len=0.9),
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Heatmap(
            z=dla,
            x=heads,
            y=layers,
            text=dla_annotations,
            texttemplate="%{text}",
            textfont={"size": 8},
            colorscale="Viridis",
            colorbar=dict(title="DLA Score", x=1.02, len=0.9),
        ),
        row=1, col=2,
    )

    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=2)

    fig.update_layout(
        title="Activation Patching vs Direct Logit Attribution",
        width=1300,
        height=650,
    )

    _save_figure(fig, save_path)
    return fig

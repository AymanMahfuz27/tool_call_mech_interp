"""
Token-to-token attention pattern visualization for identified key heads.

Architecture: For heads identified as important by activation patching, we visualize
their attention patterns on representative examples. This reveals *what* the head
attends to — e.g., does a "tool decision" head attend to numbers, to the word "calculate",
or to the tool list? These patterns give mechanistic insight into the circuit's strategy.

Rendering: Each attention pattern is a seq_len × seq_len heatmap with source tokens
on the y-axis and destination tokens on the x-axis. Multi-head grids use plotly
subplots to compare patterns across the circuit's key heads in a single view.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import math


def _save_figure(fig: go.Figure, save_path: Path) -> None:
    """Write both .html and .png to the given stem path.

    Pre: save_path parent directory exists or can be created.
    Post: two files written — {save_path}.html and {save_path}.png.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    stem = save_path.parent / save_path.stem

    fig.write_html(str(stem.with_suffix(".html")))
    fig.write_image(str(stem.with_suffix(".png")), scale=2)


def plot_attention_pattern(
    attention_matrix: np.ndarray,
    tokens: list[str],
    head_label: str,
    save_path: Path,
) -> go.Figure:
    """Visualize a single head's attention pattern as a token × token heatmap.

    Pre: attention_matrix is shape (seq_len, seq_len) with rows summing to ~1.0,
         tokens has length == seq_len, head_label identifies the head (e.g. "L9H7").
    Post: returns a plotly Figure and saves .html + .png to save_path.

    Rows are "attending from" (query), columns are "attending to" (key). Bright
    cells show where the head routes information, which is the core of mechanistic
    interpretability — we want to see if tool-decision heads attend to specific
    semantic cues like numbers or function names.
    """
    if not isinstance(attention_matrix, np.ndarray):
        raise TypeError(
            f"attention_matrix must be numpy ndarray, got {type(attention_matrix).__name__}"
        )
    seq_len = len(tokens)
    if attention_matrix.shape != (seq_len, seq_len):
        raise ValueError(
            f"attention_matrix shape {attention_matrix.shape} does not match "
            f"token count {seq_len} — expected ({seq_len}, {seq_len})"
        )

    fig = go.Figure(data=go.Heatmap(
        z=attention_matrix,
        x=tokens,
        y=tokens,
        colorscale="Blues",
        colorbar=dict(title="Attention Weight"),
        hovertemplate="from: %{y}<br>to: %{x}<br>weight: %{z:.3f}<extra></extra>",
    ))

    fig.update_layout(
        title=f"Attention Pattern — {head_label}",
        xaxis_title="Attending To (Key)",
        yaxis_title="Attending From (Query)",
        yaxis=dict(autorange="reversed"),  # first token at top
        width=max(500, seq_len * 35),
        height=max(500, seq_len * 35),
    )

    # Rotate x-axis labels for readability when tokens are long
    fig.update_xaxes(tickangle=-45)

    _save_figure(fig, save_path)
    return fig


def plot_multi_head_attention(
    attention_matrices: dict[str, np.ndarray],
    tokens: list[str],
    save_path: Path,
) -> go.Figure:
    """Grid of attention patterns for multiple heads, enabling cross-head comparison.

    Pre: attention_matrices maps head labels (e.g. "L9H7") to (seq_len, seq_len)
         arrays. tokens has length == seq_len. At least one matrix required.
    Post: returns a plotly Figure with subplots arranged in a grid and saves
         .html + .png to save_path.

    Comparing attention patterns across circuit heads reveals functional
    specialization — e.g., one head might attend to numeric tokens while
    another attends to the tool-list preamble.
    """
    if not attention_matrices:
        raise ValueError("attention_matrices must contain at least one entry")

    seq_len = len(tokens)
    for label, matrix in attention_matrices.items():
        if not isinstance(matrix, np.ndarray):
            raise TypeError(f"Matrix for '{label}' must be numpy ndarray")
        if matrix.shape != (seq_len, seq_len):
            raise ValueError(
                f"Matrix for '{label}' has shape {matrix.shape}, "
                f"expected ({seq_len}, {seq_len})"
            )

    n_heads = len(attention_matrices)
    n_cols = min(3, n_heads)
    n_rows = math.ceil(n_heads / n_cols)

    labels = list(attention_matrices.keys())

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=labels,
        horizontal_spacing=0.08,
        vertical_spacing=0.12,
    )

    for idx, (label, matrix) in enumerate(attention_matrices.items()):
        row = idx // n_cols + 1
        col = idx % n_cols + 1

        # Only show colorbar on the last subplot to avoid clutter
        show_colorbar = idx == n_heads - 1

        fig.add_trace(
            go.Heatmap(
                z=matrix,
                x=tokens,
                y=tokens,
                colorscale="Blues",
                showscale=show_colorbar,
                colorbar=dict(title="Attn") if show_colorbar else None,
                hovertemplate=f"{label}<br>from: %{{y}}<br>to: %{{x}}<br>weight: %{{z:.3f}}<extra></extra>",
            ),
            row=row,
            col=col,
        )

        fig.update_yaxes(autorange="reversed", row=row, col=col)
        fig.update_xaxes(tickangle=-45, row=row, col=col)

    cell_px = max(350, seq_len * 25)
    fig.update_layout(
        title="Multi-Head Attention Patterns",
        width=n_cols * cell_px,
        height=n_rows * cell_px,
    )

    _save_figure(fig, save_path)
    return fig

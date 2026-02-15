"""
SAE feature activation distribution plots.

Architecture: Visualizes how SAE features differentially activate between tool-call
and no-tool examples. The primary plot is a paired violin/box plot showing the
activation distribution for top features, split by class. This makes it immediately
visible which features are "tool detectors" vs "knowledge detectors."

The secondary plot ranks features by Cohen's d effect size, giving a quick summary
of which SAE features most strongly discriminate between the two decision classes.
"""

import numpy as np
import plotly.graph_objects as go
from pathlib import Path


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


def _validate_feature_inputs(
    tool_activations: np.ndarray,
    no_tool_activations: np.ndarray,
    feature_ids: list[int],
    cohen_ds: list[float],
) -> None:
    """Guard clause shared by both plot functions that take feature data.

    Pre: both activation matrices have shape (n_examples, n_features),
         feature_ids and cohen_ds have length == n_features.
    Post: raises ValueError with specific message on any mismatch.
    """
    n_features = len(feature_ids)
    if len(cohen_ds) != n_features:
        raise ValueError(
            f"feature_ids length ({n_features}) != cohen_ds length ({len(cohen_ds)})"
        )

    for name, arr in [("tool_activations", tool_activations),
                       ("no_tool_activations", no_tool_activations)]:
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"{name} must be numpy ndarray, got {type(arr).__name__}")
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2D (n_examples, n_features), got shape {arr.shape}")
        if arr.shape[1] != n_features:
            raise ValueError(
                f"{name} has {arr.shape[1]} feature columns but feature_ids has {n_features}"
            )


def plot_feature_distributions(
    tool_activations: np.ndarray,
    no_tool_activations: np.ndarray,
    feature_ids: list[int],
    cohen_ds: list[float],
    layer: int,
    save_path: Path,
) -> go.Figure:
    """Paired violin plots of SAE feature activations, split by tool/no-tool class.

    Pre: tool_activations and no_tool_activations are shape (n_examples, n_features),
         feature_ids identifies which SAE features these columns correspond to,
         cohen_ds is the pre-computed effect size for each feature, layer is the
         transformer layer index.
    Post: returns a plotly Figure with one violin pair per feature (ordered by
         descending |Cohen's d|) and saves .html + .png.

    Each violin pair makes it visually obvious whether a feature fires more for
    tool-call prompts (suggesting a "tool detector") or no-tool prompts.
    """
    _validate_feature_inputs(tool_activations, no_tool_activations, feature_ids, cohen_ds)

    # Sort features by descending |Cohen's d| so most discriminative appear first
    sort_order = np.argsort(-np.abs(cohen_ds))
    sorted_ids = [feature_ids[i] for i in sort_order]
    sorted_ds = [cohen_ds[i] for i in sort_order]

    fig = go.Figure()

    for rank, idx in enumerate(sort_order):
        fid = feature_ids[idx]
        d = cohen_ds[idx]
        x_label = f"F{fid} (d={d:.2f})"

        # Tool-call class (left side of violin)
        fig.add_trace(go.Violin(
            y=tool_activations[:, idx],
            x=[x_label] * tool_activations.shape[0],
            name="Tool Call" if rank == 0 else None,
            legendgroup="tool",
            side="negative",
            line_color="steelblue",
            showlegend=rank == 0,
            scalemode="width",
            meanline_visible=True,
        ))

        # No-tool class (right side of violin)
        fig.add_trace(go.Violin(
            y=no_tool_activations[:, idx],
            x=[x_label] * no_tool_activations.shape[0],
            name="No Tool" if rank == 0 else None,
            legendgroup="no_tool",
            side="positive",
            line_color="firebrick",
            showlegend=rank == 0,
            scalemode="width",
            meanline_visible=True,
        ))

    fig.update_layout(
        title=f"SAE Feature Activation Distributions — Layer {layer}",
        xaxis_title="Feature (ordered by |Cohen's d|)",
        yaxis_title="Activation Value",
        violingap=0.1,
        violinmode="overlay",
        width=max(800, len(feature_ids) * 120),
        height=600,
        legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99),
    )

    fig.update_xaxes(tickangle=-45)

    _save_figure(fig, save_path)
    return fig


def plot_feature_ranking(
    feature_ids: list[int],
    cohen_ds: list[float],
    layer: int,
    save_path: Path,
) -> go.Figure:
    """Bar chart of Cohen's d values for top SAE features, sorted by magnitude.

    Pre: feature_ids and cohen_ds have equal length, layer is a valid layer index.
    Post: returns a plotly Figure with horizontal bars and saves .html + .png.

    This gives a quick "leaderboard" of which features most strongly discriminate
    between tool-call and no-tool prompts. Features with positive d activate more
    for tool calls; negative d activate more for no-tool.
    """
    if len(feature_ids) != len(cohen_ds):
        raise ValueError(
            f"feature_ids length ({len(feature_ids)}) != cohen_ds length ({len(cohen_ds)})"
        )
    if not feature_ids:
        raise ValueError("feature_ids must be non-empty")

    # Sort by descending |Cohen's d|
    sort_order = np.argsort(-np.abs(cohen_ds))
    sorted_ids = [feature_ids[i] for i in sort_order]
    sorted_ds = [cohen_ds[i] for i in sort_order]

    # Color by sign: positive d (tool-favoring) in blue, negative in red
    colors = ["steelblue" if d >= 0 else "firebrick" for d in sorted_ds]
    labels = [f"Feature {fid}" for fid in sorted_ids]

    fig = go.Figure(data=go.Bar(
        x=sorted_ds,
        y=labels,
        orientation="h",
        marker_color=colors,
        hovertemplate="Feature %{y}<br>Cohen's d: %{x:.3f}<extra></extra>",
    ))

    # Vertical line at zero and at the significance threshold
    fig.add_vline(x=0, line_dash="solid", line_color="black", line_width=1)
    fig.add_vline(x=0.5, line_dash="dash", line_color="gray", line_width=1,
                  annotation_text="d=0.5 threshold", annotation_position="top right")
    fig.add_vline(x=-0.5, line_dash="dash", line_color="gray", line_width=1)

    fig.update_layout(
        title=f"SAE Feature Ranking by Cohen's d — Layer {layer}",
        xaxis_title="Cohen's d (positive = tool-favoring)",
        yaxis_title="SAE Feature",
        yaxis=dict(autorange="reversed"),  # highest |d| at top
        width=800,
        height=max(400, len(feature_ids) * 30),
    )

    _save_figure(fig, save_path)
    return fig

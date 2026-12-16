"""Generate the paper figures: uv run python src/plot.py --help."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import math
import os
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import click
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from matplotlib.patches import (
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    Rectangle,
)
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    ScalarFormatter,
    StrMethodFormatter,
)
from matplotlib.transforms import Bbox

import local_data

# Typography

MATPLOTLIB_BASE_SIZE = 10.0

# The layout helpers size panels for this scale of the printed figure.
FIGURE_GLOBAL_RENDER_SCALE = 1.2

MATPLOTLIB_TITLE_SIZE_RATIO = 1.2

MATPLOTLIB_SMALL_SIZE_RATIO = 5.0 / 6.0

MATPLOTLIB_NOTE_SIZE = MATPLOTLIB_BASE_SIZE * MATPLOTLIB_SMALL_SIZE_RATIO


def matplotlib_typography_rcparams() -> dict[str, float]:
    """Return Matplotlib's fixed default semantic font hierarchy."""
    title_size = MATPLOTLIB_BASE_SIZE * MATPLOTLIB_TITLE_SIZE_RATIO
    return {
        "font.size": MATPLOTLIB_BASE_SIZE,
        "axes.titlesize": title_size,
        "figure.titlesize": title_size,
        "axes.labelsize": MATPLOTLIB_BASE_SIZE,
        "xtick.labelsize": MATPLOTLIB_BASE_SIZE,
        "ytick.labelsize": MATPLOTLIB_BASE_SIZE,
        "legend.fontsize": MATPLOTLIB_BASE_SIZE,
        "legend.title_fontsize": MATPLOTLIB_BASE_SIZE,
    }


# Style

FIGURE_WIDTH = 12.0

LAYOUT_SCALE = 0.74


def figsize(w: float, h: float) -> tuple[float, float]:
    """Return the historical recipe's initial canvas geometry in inches.

    Plot styling is unaffected; fonts, lines, and markers inherit Matplotlib
    defaults.
    """
    return (w * LAYOUT_SCALE, h * LAYOUT_SCALE)


def set_square_subplot_height(fig, axes, displayed_height_px: float) -> None:
    """Resize a canvas so square data axes render at ``displayed_height_px``.

    Width stays tied to height. This changes only plot geometry: text and data
    glyphs retain Matplotlib's shared defaults.
    """
    assert displayed_height_px > 0
    axes = tuple(axes)
    assert axes
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    extents = [axis.get_window_extent(renderer=renderer) for axis in axes]
    for extent in extents:
        assert np.isclose(extent.width, extent.height, rtol=1e-6), extent
    points_per_display_pixel = 72.0 / fig.dpi
    heights_points = [extent.height * points_per_display_pixel for extent in extents]
    assert max(heights_points) - min(heights_points) < 0.01, heights_points
    current_height_px = heights_points[0] * FIGURE_GLOBAL_RENDER_SCALE
    resize_factor = displayed_height_px / current_height_px

    # Scale the subplot block while preserving its outer gutters in physical
    # points. Fonts and legends therefore retain their standard size instead of
    # being squeezed together when a recipe requests a smaller data area.
    bounds_points = [
        (
            extent.x0 * points_per_display_pixel,
            extent.y0 * points_per_display_pixel,
            extent.width * points_per_display_pixel,
            extent.height * points_per_display_pixel,
        )
        for extent in extents
    ]
    block_x0 = min(x for x, _y, _width, _height in bounds_points)
    block_y0 = min(y for _x, y, _width, _height in bounds_points)
    block_x1 = max(x + width for x, _y, width, _height in bounds_points)
    block_y1 = max(y + height for _x, y, _width, height in bounds_points)
    figure_width_points = fig.get_figwidth() * 72.0
    figure_height_points = fig.get_figheight() * 72.0
    right_gutter = figure_width_points - block_x1
    top_gutter = figure_height_points - block_y1
    new_width_points = block_x0 + (block_x1 - block_x0) * resize_factor + right_gutter
    new_height_points = block_y0 + (block_y1 - block_y0) * resize_factor + top_gutter
    fig.set_size_inches(new_width_points / 72.0, new_height_points / 72.0, forward=True)
    for axis, (x, y, width, height) in zip(axes, bounds_points, strict=True):
        resized_x = block_x0 + (x - block_x0) * resize_factor
        resized_y = block_y0 + (y - block_y0) * resize_factor
        axis.set_position(
            (
                resized_x / new_width_points,
                resized_y / new_height_points,
                width * resize_factor / new_width_points,
                height * resize_factor / new_height_points,
            )
        )
    fig.draw_without_rendering()
    resized = axes[0].get_window_extent(renderer=fig.canvas.get_renderer())
    resized_height_px = resized.height * 72.0 / fig.dpi * FIGURE_GLOBAL_RENDER_SCALE
    assert np.isclose(resized_height_px, displayed_height_px, atol=0.1), (
        resized_height_px,
        displayed_height_px,
    )


def pack_horizontal_axes(fig, axes, gap_font_sizes: float = 1.0) -> None:
    """Pack axes left-to-right using their rendered labels as boundaries."""
    assert gap_font_sizes >= 0
    axes = tuple(axes)
    assert len(axes) > 1
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    gap_pixels = mpl.rcParams["font.size"] * fig.dpi / 72.0 * gap_font_sizes
    previous_right = axes[0].get_tightbbox(renderer=renderer).x1
    for axis in axes[1:]:
        tight_bbox = axis.get_tightbbox(renderer=renderer)
        shift_pixels = previous_right + gap_pixels - tight_bbox.x0
        position = axis.get_position()
        axis.set_position(
            (
                position.x0 + shift_pixels / fig.bbox.width,
                position.y0,
                position.width,
                position.height,
            )
        )
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        previous_right = axis.get_tightbbox(renderer=renderer).x1


def pack_horizontal_axis_columns(fig, axes, gap_font_sizes: float = 1.0) -> None:
    """Pack a grid's columns while preserving alignment between its rows."""
    assert gap_font_sizes >= 0
    rows = tuple(tuple(row) for row in axes)
    assert rows
    column_count = len(rows[0])
    assert column_count > 1
    assert all(len(row) == column_count for row in rows)

    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    gap_pixels = mpl.rcParams["font.size"] * fig.dpi / 72.0 * gap_font_sizes
    previous_right = max(row[0].get_tightbbox(renderer=renderer).x1 for row in rows)
    for column_index in range(1, column_count):
        column = tuple(row[column_index] for row in rows)
        current_left = min(axis.get_tightbbox(renderer=renderer).x0 for axis in column)
        shift_pixels = previous_right + gap_pixels - current_left
        for axis in column:
            position = axis.get_position()
            axis.set_position(
                (
                    position.x0 + shift_pixels / fig.bbox.width,
                    position.y0,
                    position.width,
                    position.height,
                )
            )
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        previous_right = max(
            axis.get_tightbbox(renderer=renderer).x1 for axis in column
        )


def center_axes_block(fig, axes, reference_axes) -> None:
    """Center one axes block on the rendered content of another."""
    axes = tuple(axes)
    reference_axes = tuple(reference_axes)
    assert axes
    assert reference_axes
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    block = Bbox.union([axis.get_tightbbox(renderer=renderer) for axis in axes])
    reference = Bbox.union(
        [axis.get_tightbbox(renderer=renderer) for axis in reference_axes]
    )
    shift_pixels = (reference.x0 + reference.x1) / 2.0 - (block.x0 + block.x1) / 2.0
    for axis in axes:
        position = axis.get_position()
        axis.set_position(
            (
                position.x0 + shift_pixels / fig.bbox.width,
                position.y0,
                position.width,
                position.height,
            )
        )


# Colour roles
#
# Each hue family has one meaning in every figure:
#
# - blue and orange: the scoring method (zero-shot and linear probe);
# - purples and greens: the data source of a functional region
#   (annotation-derived and alignment-projected), in tab20c shades;
# - brown, olive and cyan: the training recipe (LINEAGES);
# - greys: ordinal or neutral scales, such as model size.
#
# The scoring and recipe colours are Matplotlib's tab10. tab10 in its default
# order is not safe under simulated protanopia and deuteranopia, so the
# colours that share a figure were chosen to stay apart there.

TEXT_COLOR = "#1f1e1b"

NEUTRAL = "0.45"

NEUTRAL_FILL = "0.8"

# Blue and orange mean the scoring method, and nothing else.
SCORING_PROTOCOL_COLORS = {
    "llr": "tab:blue",
    "probe": "tab:orange",
}

_TAB20C = [mpl.colors.to_hex(color) for color in mpl.color_sequences["tab20c"]]

# Two hue families, one per data source: the annotation-derived regions are
# three shades of purple and the alignment-projected regions two of green.
REGION_COLORS = {
    "cds": _TAB20C[12],
    "upstream": _TAB20C[13],
    "downstream": _TAB20C[14],
    "ncrna_exon": _TAB20C[8],
    "ccre_non_promoter": _TAB20C[9],
}

# Model size is ordinal: shades of one neutral hue, darker for larger models.
# The palest greys are skipped because they are hard to see on a white page,
# and black is skipped so that marker outlines stay visible.
PARAM_CMAP = mpl.colormaps["Greys"]

PARAM_CMAP_RANGE = (0.4, 0.8)

# Blue and orange are reserved for the scoring methods, so the shared AUPRC
# scale is neutral. The ends are clipped so that the lowest cells stay visible
# and the highest are not solid black.
HEATMAP_CMAP = ListedColormap(mpl.colormaps["Greys"](np.linspace(0.08, 0.8, 256)))


def tint(color, strength: float) -> tuple[float, float, float]:
    """Blend a colour with white; ``strength`` 1 returns the colour itself."""
    rgb = np.asarray(mpl.colors.to_rgb(color))
    return tuple(1.0 - strength * (1.0 - rgb))


def shade(color, strength: float) -> tuple[float, float, float]:
    """Blend a colour with black; ``strength`` 1 returns the colour itself."""
    return tuple(strength * np.asarray(mpl.colors.to_rgb(color)))


# Small text in a series colour is darkened: tab:orange alone is too pale to read.
SERIES_TEXT_SHADE = 0.7

SCORING_PROTOCOL_LINESTYLES = {
    "llr": "--",
    "probe": "-",
}

MODEL_FAMILY_MARKERS = {
    "marindna": "o",
    "evo2": "s",
}

COMPARISON_ERRORBAR_ALPHA = 1.0

X_LABEL_PAD = 0

LEGEND_KW = dict(
    frameon=False,
    handletextpad=0.3,
    columnspacing=2.2,
    borderpad=0.4,
)


def palette(param_counts: list[int]) -> dict[int, tuple]:
    cmap = PARAM_CMAP
    light, dark = PARAM_CMAP_RANGE
    if len(param_counts) == 1:
        return {param_counts[0]: cmap((light + dark) / 2)}
    return {
        p: cmap(light + (dark - light) * i / (len(param_counts) - 1))
        for i, p in enumerate(param_counts)
    }


def params_label(num_params: int | float) -> str:
    n = int(num_params)
    if n >= 1_000_000_000:
        return f"{round(n / 1e9)}B"
    return f"{round(n / 1e6)}M"


def shape_legend_handles(include_reference: bool = True):
    """Proxy artists for the marker-shape legend (no axes side-effects)."""
    common = dict(
        color="w",
        markerfacecolor="white",
        markeredgecolor="k",
        linestyle="",
    )
    sweep = Line2D([0], [0], marker="o", **common)
    transferred = Line2D([0], [0], marker="s", **common)
    handles = [sweep, transferred]
    labels = ["Sweep", "Transferred"]
    if include_reference:
        handles.append(Line2D([0], [0], marker="*", markersize=10, **common))
        labels.append("Control (reference)")
    return handles, labels


def params_legend_handles(palette: dict, params: list[int]):
    """Proxy artists for the per-scale params legend (square markers, scale color)."""
    sorted_params = sorted(params)
    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            markerfacecolor=palette[p],
            markeredgecolor="k",
            linestyle="",
        )
        for p in sorted_params
    ]
    labels = [params_label(p) for p in sorted_params]
    return handles, labels


TWO_LEGEND_KW = {**LEGEND_KW, "columnspacing": 0.6, "handlelength": 0.9}


def attach_legends_below(
    fig,
    palette: dict,
    params: list[int],
    include_reference: bool = True,
    legend_y: float = 0.09,
    gap: float = 0.03,
) -> None:
    """Two horizontal figure-level legends (`model params` + `run type`) placed
    as a single block, centered on x=0.5, just below the axes.

    The pair is centered by measuring each legend's rendered width and seating
    them symmetrically with a fixed `gap` — so the block stays centered no matter
    how many entries each legend has (e.g. with or without the control marker).
    Centering is on the *plotted content* (the axes block incl. their labels),
    not the raw figure: figures save with ``bbox_inches='tight'``, which crops to
    that content, so its center — not x=0.5 — is what reads as centered.
    """
    p_handles, p_labels = params_legend_handles(palette, params)
    s_handles, s_labels = shape_legend_handles(include_reference=include_reference)

    # Seat both at the left provisionally; positions are fixed up after measuring.
    leg_params = fig.legend(
        p_handles,
        p_labels,
        ncol=len(p_handles),
        title="Model parameters",
        loc="upper left",
        bbox_to_anchor=(0.0, legend_y),
        **TWO_LEGEND_KW,
    )
    fig.add_artist(leg_params)
    leg_shape = fig.legend(
        s_handles,
        s_labels,
        ncol=len(s_handles),
        title="Run type",
        loc="upper left",
        bbox_to_anchor=(0.0, legend_y),
        **TWO_LEGEND_KW,
    )

    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    fw = fig.bbox.width
    # Visual center of the plotted content (axes + their tick/axis labels).
    content = Bbox.union(
        [a.get_tightbbox(renderer) for a in fig.axes if a.get_visible()]
    )
    center = (content.x0 + content.x1) / 2.0 / fw
    w1 = leg_params.get_window_extent().width / fw
    w2 = leg_shape.get_window_extent().width / fw
    x0 = center - (w1 + gap + w2) / 2.0
    leg_params.set_bbox_to_anchor((x0, legend_y), transform=fig.transFigure)
    leg_shape.set_bbox_to_anchor((x0 + w1 + gap, legend_y), transform=fig.transFigure)


def attach_stacked_legends_right(
    fig,
    ax,
    palette: dict,
    params: list[int],
    *,
    include_reference: bool = True,
) -> None:
    """Stack two one-column legend groups to the right of one subplot."""
    param_handles, param_labels = params_legend_handles(palette, params)
    param_legend = fig.legend(
        param_handles,
        param_labels,
        ncol=1,
        title="Model parameters",
        loc="upper left",
        bbox_to_anchor=(1.04, 1.08),
        bbox_transform=ax.transAxes,
        alignment="left",
        **TWO_LEGEND_KW,
    )
    fig.add_artist(param_legend)
    run_handles, run_labels = shape_legend_handles(include_reference=include_reference)
    fig.legend(
        run_handles,
        run_labels,
        ncol=1,
        title="Run type",
        loc="lower left",
        bbox_to_anchor=(1.04, -0.10),
        bbox_transform=ax.transAxes,
        alignment="left",
        **TWO_LEGEND_KW,
    )


def set_plain_decimal_yticks(ax) -> None:
    """Force y-axis tick labels to plain decimals (no scientific notation).

    Works for both linear and log y-scales. On log scales matplotlib's default
    LogFormatter renders values like ``6×10⁻¹``; in this figure's loss range
    (~0.5–1.5) plain decimals are more readable.
    """
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    fmt.set_useOffset(False)
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_formatter(fmt)


# Sweep

CONTROL_ROLES = ("positive-control", "negative-control")


class _AutoGridLocator(MaxNLocator):
    """Choose a readable subset of integer positions on an equal-spaced grid."""

    def __init__(self, grid_size: int) -> None:
        assert grid_size > 1
        self._grid_size = grid_size
        super().__init__(nbins="auto", integer=True, min_n_ticks=min(3, grid_size))

    def tick_values(self, vmin: float, vmax: float):
        ticks = super().tick_values(
            max(vmin, 0.0), min(vmax, float(self._grid_size - 1))
        )
        return [
            tick
            for tick in ticks
            if 0 <= tick < self._grid_size and math.isclose(tick, round(tick))
        ]


def _interpolate_x(
    value: float, grid_values: list[float], grid_xs: list[int], log_scale: bool
) -> float:
    """Map a hparam value to an evenly-spaced grid x (log/linear). Extrapolates."""
    if log_scale:
        t = math.log(value)
        gt = [math.log(g) for g in grid_values]
    else:
        t, gt = value, list(grid_values)
    if t <= gt[0]:
        slope = (grid_xs[1] - grid_xs[0]) / (gt[1] - gt[0])
        return grid_xs[0] + slope * (t - gt[0])
    if t >= gt[-1]:
        slope = (grid_xs[-1] - grid_xs[-2]) / (gt[-1] - gt[-2])
        return grid_xs[-1] + slope * (t - gt[-1])
    for i in range(len(gt) - 1):
        if gt[i] <= t <= gt[i + 1]:
            frac = (t - gt[i]) / (gt[i + 1] - gt[i])
            return grid_xs[i] + frac * (grid_xs[i + 1] - grid_xs[i])
    return grid_xs[-1]


def plot_axis(
    ax,
    df: pd.DataFrame,
    *,
    axis_role: str,
    axis_field: str,
    axis_label: str,
    log_scale: bool,
    palette: dict,
    value_formatter=None,
    native_numeric_axis: bool = False,
    include_negative_control: bool = True,
    y_field: str = "eval_loss",
    y_label: str = "Loss",
) -> None:
    """Plot `y_field` vs `axis_field` for the relevant rows. One series per param scale.

    Includes:
      - sweep points for runs with role == axis_role  (circles)
      - per-scale positive-control                    (square, on grid center)
      - 1B-only negative-control                      (square, x-position interpolated)
    """
    sub = (
        df[df["role"].isin([axis_role, *CONTROL_ROLES])]
        .dropna(subset=[axis_field, y_field])
        .copy()
    )

    # Union x grid: every unique axis value seen in sweep + positive-control. Negative
    # control's value is interpolated on top of this grid (it's untransferred).
    grid_mask = sub["role"].isin([axis_role, "positive-control"])
    grid_values = sorted(sub.loc[grid_mask, axis_field].unique().tolist())
    grid_xs = list(range(len(grid_values)))
    grid_lookup = {v: i for i, v in enumerate(grid_values)}

    for params in sorted(sub["params"].unique()):
        scale = sub[sub["params"] == params]
        color = palette[int(params)]

        # Per-scale line: connect mean y at each axis value, ascending.
        line_pts = (
            scale[scale["role"].isin([axis_role, "positive-control"])]
            .groupby(axis_field, as_index=False)[y_field]
            .mean()
            .sort_values(axis_field)
        )
        if not line_pts.empty:
            line_xs = (
                line_pts[axis_field].to_numpy()
                if native_numeric_axis
                else [grid_lookup[v] for v in line_pts[axis_field]]
            )
            ax.plot(
                line_xs,
                line_pts[y_field].values,
                color=color,
                alpha=0.6,
                zorder=2,
            )

        # Sweep points: circles, raw individual runs.
        sweep = scale[scale["role"] == axis_role]
        if not sweep.empty:
            sweep_xs = (
                sweep[axis_field].to_numpy()
                if native_numeric_axis
                else [grid_lookup[v] for v in sweep[axis_field]]
            )
            ax.scatter(
                sweep_xs,
                sweep[y_field].values,
                color=color,
                marker="o",
                edgecolors="k",
                zorder=3,
            )

        # Positive control: square, sits at the grid center value (same for every scale).
        pos = scale[scale["role"] == "positive-control"]
        if not pos.empty:
            pos_xs = (
                pos[axis_field].to_numpy()
                if native_numeric_axis
                else [grid_lookup[v] for v in pos[axis_field]]
            )
            ax.scatter(
                pos_xs,
                pos[y_field].values,
                color=color,
                marker="s",
                edgecolors="k",
                zorder=4,
            )

        # Negative control (1B only): star at the (interpolated) untransferred value.
        neg = (
            scale[scale["role"] == "negative-control"]
            if include_negative_control
            else scale.iloc[0:0]
        )
        if not neg.empty:
            for _, row in neg.iterrows():
                x = (
                    float(row[axis_field])
                    if native_numeric_axis
                    else _interpolate_x(
                        float(row[axis_field]), grid_values, grid_xs, log_scale
                    )
                )
                ax.scatter(
                    [x],
                    [row[y_field]],
                    color=color,
                    marker="*",
                    s=100,
                    edgecolors="k",
                    zorder=4,
                )

    if native_numeric_axis:
        if log_scale:
            ax.set_xscale("log")
        ax.margins(x=0.06)
    else:
        assert value_formatter is not None
        # Keep the equal-spaced sweep grid, but let Matplotlib decide how many
        # labels fit at the rendered axis width. The formatter maps the selected
        # integer grid positions back to their underlying hyperparameter values.
        ax.set_xlim(-0.4, len(grid_values) - 0.6)
        ax.xaxis.set_major_locator(_AutoGridLocator(len(grid_values)))
        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda position, _index: (
                    value_formatter(grid_values[round(position)])
                    if math.isclose(position, round(position))
                    and 0 <= round(position) < len(grid_values)
                    else ""
                )
            )
        )
        ax.tick_params(axis="x", labelrotation=30)
        for label in ax.get_xticklabels():
            label.set_ha("right")
    ax.set_xlabel(axis_label, labelpad=X_LABEL_PAD)
    ax.set_ylabel(y_label)
    ax.grid(False)


# Hyperparameter transfer

def plot_hyperparameter_transfer(
    df: pd.DataFrame, palette: dict, params: list[int]
) -> Figure:
    """Three sweeps and a legend cell in a single-column 2x2 grid."""
    fig, grid = plt.subplots(2, 2, figsize=figsize(6.5, 6.8))
    axes = list(grid.flat)[:3]
    for ax, (role, field, label, log_scale) in zip(axes, _HYPER_COLS, strict=True):
        plot_axis(
            ax,
            df,
            axis_role=role,
            axis_field=field,
            axis_label=r"$\eta_H$" if role == "learning_rate" else label,
            log_scale=log_scale,
            palette=palette,
            native_numeric_axis=True,
            include_negative_control=(role == "learning_rate"),
        )
        ax.set_box_aspect(1)
    for ax, letter in zip(axes, "ABC", strict=True):
        ax.set_title(letter, loc="left", weight="bold")
    legend_ax = grid[1, 1]
    legend_ax.set_box_aspect(1)
    legend_ax.set_axis_off()
    fig.tight_layout(h_pad=1.3, w_pad=0.7)
    param_handles, param_labels = params_legend_handles(palette, params)
    param_legend = legend_ax.legend(
        param_handles,
        param_labels,
        title="Model parameters",
        loc="upper left",
        bbox_to_anchor=(0, 1.05),
        alignment="left",
        **TWO_LEGEND_KW,
    )
    legend_ax.add_artist(param_legend)
    run_handles, _ = shape_legend_handles(include_reference=True)
    legend_ax.legend(
        run_handles,
        ["Sweep", "Transferred", "Reference"],
        title="Run type",
        loc="lower left",
        bbox_to_anchor=(0, -0.05),
        alignment="left",
        **TWO_LEGEND_KW,
    )
    return fig


# Regional

REGIONAL_SUBPLOT_HEIGHT_PX = 148.0

_REGION_ROWS: tuple[tuple[str, str], ...] = (
    ("cds", "CDS"),
    ("upstream", "Upstream"),
    ("downstream", "Downstream"),
)

_HYPER_COLS: tuple[tuple[str, str, str, bool], ...] = (
    ("learning_rate", "learning_rate", "Learning rate (η)", True),
    ("beta2", "beta2", "β₂", False),
    ("epsilon", "epsilon", "ε", True),
)


def plot_regional(df: pd.DataFrame, palette: dict, params: list[int]) -> Figure:
    """3x3 grid: per-region transfer loss vs each tuned hyper.

    Rows are genomic regions (CDS / upstream / downstream); columns are the
    swept hypers (learning rate / β₂ / ε). y is `eval/val_<region>/loss` from
    the corresponding region column in the transfer CSV. Free y-axis per cell.
    Negative controls are omitted (this figure focuses on transfer-vs-direct
    sweep shapes per region).
    """
    fig, axes = plt.subplots(3, 3, figsize=figsize(FIGURE_WIDTH, 8.8))
    for r, (region_key, region_label) in enumerate(_REGION_ROWS):
        y_field = f"eval_loss_{region_key}"
        for c, (axis_role, axis_field, axis_label, log_scale) in enumerate(_HYPER_COLS):
            ax = axes[r, c]
            plot_axis(
                ax,
                df,
                axis_role=axis_role,
                axis_field=axis_field,
                axis_label=axis_label if r == 2 else "",
                log_scale=log_scale,
                palette=palette,
                native_numeric_axis=True,
                include_negative_control=False,
                y_field=y_field,
                y_label=f"{region_label} loss" if c == 0 else "",
            )
            if r != 2:
                ax.tick_params(axis="x", labelbottom=False)
                ax.set_xlabel("")
            ax.set_box_aspect(1)
    fig.tight_layout(rect=(0, 0.15, 1, 1), h_pad=0.5, w_pad=0)
    set_square_subplot_height(fig, axes.flat, REGIONAL_SUBPLOT_HEIGHT_PX)
    pack_horizontal_axis_columns(fig, axes)
    attach_legends_below(
        fig,
        palette,
        params,
        include_reference=False,
        legend_y=0.13,
    )
    return fig


# Loss scaling

LOSS_SCALING_SUBPLOT_HEIGHT_PX = 268.5


def _fit_kaplan_law(
    params: np.ndarray, losses: np.ndarray, report_path: Path
) -> tuple[float, float, float]:
    """Fit L(N) = A * N^(-alpha) + L_inf via nonlinear least squares.

    Returns (A, alpha, L_inf). L_inf is the irreducible-loss asymptote.

    Raises RuntimeError if the optimizer did not converge, if any scipy warning
    fires during the call, if the parameter covariance is non-finite (parameters
    unidentifiable), or if any fit parameter lands within `bound_tol_frac` of a
    bound (which would indicate the bound is binding rather than the data
    determining the parameter).
    """

    def kaplan(N, A, alpha, L_inf):
        return A * N ** (-alpha) + L_inf

    from scipy.optimize import curve_fit  # Slow to import; only this fit needs it.

    L_min = float(np.min(losses))
    L_inf0 = max(0.0, L_min - 0.1)
    alpha0 = 0.1
    N_med = float(np.median(params))
    A0 = max((float(np.median(losses)) - L_inf0) * (N_med**alpha0), 1.0)

    lower = np.array([0.0, 0.0, 0.0])
    upper = np.array([np.inf, 5.0, L_min])
    names = ("A", "alpha", "L_inf")

    with warnings.catch_warnings():
        # Treat any scipy/numpy warning during the fit (covariance estimation,
        # convergence, divide-by-zero, etc.) as a hard failure.
        warnings.simplefilter("error")
        popt, pcov, infodict, mesg, ier = curve_fit(
            kaplan,
            params,
            losses,
            p0=[A0, alpha0, L_inf0],
            bounds=(lower, upper),
            maxfev=10000,
            full_output=True,
        )

    # ier ∈ {1, 2, 3, 4} indicates a successful termination of the underlying
    # least-squares algorithm; everything else (0, 5, ...) is a non-convergence.
    if ier not in (1, 2, 3, 4):
        raise RuntimeError(f"Kaplan fit did not converge: ier={ier}, mesg={mesg!r}")

    if not np.all(np.isfinite(pcov)):
        raise RuntimeError(
            f"Kaplan fit covariance is non-finite (parameters unidentifiable): pcov={pcov!r}"
        )

    # Reject fits where any parameter is glued to a bound. For finite bounds use a
    # fraction of the bound interval; for the semi-infinite A upper bound use a
    # fraction of the parameter scale.
    bound_tol_frac = 0.01
    for val, lo, hi, name in zip(popt, lower, upper, names, strict=True):
        scale = (hi - lo) if np.isfinite(hi) else max(abs(val), 1.0)
        margin = bound_tol_frac * scale
        if val - lo < margin or (np.isfinite(hi) and hi - val < margin):
            raise RuntimeError(
                f"Kaplan fit parameter {name}={val:.6g} is at bound "
                f"(lo={lo}, hi={hi}, margin={margin:.3g})"
            )

    A_fit, alpha_fit, L_inf_fit = float(popt[0]), float(popt[1]), float(popt[2])
    _write_kaplan_fit_report(
        params,
        losses,
        A_fit,
        alpha_fit,
        L_inf_fit,
        pcov,
        lower,
        upper,
        names,
        report_path,
    )
    return A_fit, alpha_fit, L_inf_fit


def _write_kaplan_fit_report(
    params: np.ndarray,
    losses: np.ndarray,
    A: float,
    alpha: float,
    L_inf: float,
    pcov: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    names: tuple[str, ...],
    report_path: Path,
) -> None:
    """Write Kaplan fit parameters, bounds, std-errs, and residual stats to a report file."""
    pred = A * params ** (-alpha) + L_inf
    resid = losses - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    max_abs = float(np.max(np.abs(resid)))
    perr = np.sqrt(np.diag(pcov))
    values = (A, alpha, L_inf)

    lines = [
        "Kaplan scaling-law fit",
        "======================",
        "",
        "L(N) = A · N^(-α) + L_∞",
        "",
        f"data points : {len(params)}",
        f"RMSE        : {rmse:.4g}",
        f"max |resid| : {max_abs:.4g}",
        "",
        f"{'param':<6} {'value':>14} {'± std err':>14}    bounds",
    ]
    for name, val, err, lo, hi in zip(names, values, perr, lower, upper, strict=True):
        hi_str = "∞" if not np.isfinite(hi) else f"{hi:.4g}"
        lines.append(f"{name:<6} {val:>14.6g} {err:>14.3g}    [{lo:.4g}, {hi_str}]")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n")


def plot_loss_scaling(
    history: pd.DataFrame, results: pd.DataFrame, palette: dict
) -> Figure:
    """Training trajectories, supporting the main scaling figure."""
    name_to_params = dict(zip(results["run_name"], results["params"], strict=True))
    history = history.assign(params=history["run_name"].map(name_to_params))
    # Log-x cannot show step=0; the step-0 eval is pre-training and not informative anyway.
    history = history[history["step"] > 0]

    fig, ax = plt.subplots(figsize=figsize(FIGURE_WIDTH / 2, 6.5))
    sub = history[history["metric"] == "train/loss"]
    for params in sorted(sub["params"].unique()):
        line = sub[sub["params"] == params].sort_values("step")
        ax.plot(
            line["step"],
            line["value"],
            color=palette[int(params)],
            zorder=2,
        )
        # The curves never cross, so each is named at its right-hand end.
        ax.annotate(
            params_label(params),
            (line["step"].iloc[-1], line["value"].iloc[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=MATPLOTLIB_NOTE_SIZE,
            annotation_clip=False,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Step", labelpad=X_LABEL_PAD)
    ax.set_ylabel("Train loss")
    ax.grid(False)
    ax.set_box_aspect(1)
    # Loss values span ~0.5–1.5; render as plain decimals rather than 6×10⁻¹ etc.
    set_plain_decimal_yticks(ax)

    fig.tight_layout()
    set_square_subplot_height(fig, [ax], LOSS_SCALING_SUBPLOT_HEIGHT_PX)
    return fig


def _plot_smoothed_training_loss(
    ax: Axes, results: pd.DataFrame, report_path: Path
) -> None:
    """Promote the original inset fit without extending its observed size range."""
    fit_df = results.dropna(subset=["params", "train100"]).sort_values("params")
    assert len(fit_df) == 8 and fit_df["params"].is_unique
    P = fit_df["params"].astype(float).to_numpy()
    L = fit_df["train100"].astype(float).to_numpy()
    A, alpha, L_inf = _fit_kaplan_law(P, L, report_path)
    pred = A * P ** (-alpha) + L_inf
    r2 = 1.0 - float(np.sum((L - pred) ** 2)) / float(np.sum((L - L.mean()) ** 2))
    P_grid = np.geomspace(P.min(), P.max(), 200)
    ax.plot(P_grid, A * P_grid ** (-alpha) + L_inf, color="0.2", zorder=2)
    ax.scatter(P, L, color="black", edgecolors="k", zorder=3)
    ax.set_ylabel("Smoothed training\nloss")
    ax.text(
        0.97, 0.95, rf"$\alpha = {alpha:.3f}$" + "\n" + rf"$R^2 = {r2:.3f}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=MATPLOTLIB_NOTE_SIZE,
    )


# Scaling

FINAL_STEP = 215573

SCALING_SUBPLOT_HEIGHT_PX = 112.0

REDUNDANT_LABEL_HEIGHT_FONT_SIZES = 1.4


MENDELIAN_SUBSETS: tuple[tuple[str, str], ...] = (
    ("missense_variant", "Missense"),
    ("splicing", "Splicing"),
    ("synonymous_variant", "Synonymous"),
    ("tss_proximal", "Promoter"),
    ("5_prime_UTR_variant", "5′ UTR"),
    ("3_prime_UTR_variant", "3′ UTR"),
)

SGE_SUBSETS: tuple[tuple[str, str], ...] = (
    ("missense_variant", "Missense"),
    ("splicing", "Splicing"),
)

SCALING_SUBSETS = {
    "mendelian_traits": MENDELIAN_SUBSETS,
    "sge": SGE_SUBSETS,
}

READOUTS: tuple[tuple[str, str, str], ...] = (
    ("minus_llr_avg", "Zero-shot LLR", "llr"),
    ("probe_score", "Linear probe", "probe"),
)


def _scaling_plot_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    *,
    title: str,
    show_xlabel: bool,
    show_ylabel: bool,
) -> None:
    """Draw paired readout scaling curves for one consequence."""
    assert set(data["score_type"]) == {score for score, *_ in READOUTS}
    for score_type, _label, protocol in READOUTS:
        series = data[data["score_type"] == score_type].sort_values("params")
        assert len(series) == 8
        color = SCORING_PROTOCOL_COLORS[protocol]
        ax.plot(
            series["params"],
            series["value"] * 100.0,
            color=color,
            linestyle=SCORING_PROTOCOL_LINESTYLES[protocol],
            zorder=3,
        )
        ax.errorbar(
            series["params"],
            series["value"] * 100.0,
            yerr=series["se"] * 100.0,
            fmt="none",
            ecolor=color,
            alpha=COMPARISON_ERRORBAR_ALPHA,
            capsize=0,
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_title(title)
    if show_xlabel:
        ax.set_xlabel("Model parameters", labelpad=X_LABEL_PAD)
    if show_ylabel:
        ax.set_ylabel("AUPRC (%)")
    ax.grid(False)
    ax.margins(x=0.06)
    ax.set_box_aspect(1)


def plot_scaling(data: pd.DataFrame | None = None) -> Figure:
    """Build the combined Mendelian + SGE parameter-scaling figure."""
    if data is None:
        data = local_data.load_plot_csv("vep_by_model_size")

    mosaic = [
        [
            "m_missense",
            "m_missense",
            "m_splicing",
            "m_splicing",
            "m_synonymous",
            "m_synonymous",
        ],
        ["m_promoter", "m_promoter", "m_5utr", "m_5utr", "m_3utr", "m_3utr"],
        [".", "s_missense", "s_missense", "s_splicing", "s_splicing", "."],
    ]
    fig, axes = plt.subplot_mosaic(
        mosaic,
        figsize=figsize(10.0, 9.2),
        gridspec_kw={"hspace": 0.52, "wspace": 0.16},
    )

    mendelian_axes = (
        ("m_missense", "missense_variant", "Missense"),
        ("m_splicing", "splicing", "Splicing"),
        ("m_synonymous", "synonymous_variant", "Synonymous"),
        ("m_promoter", "tss_proximal", "Promoter"),
        ("m_5utr", "5_prime_UTR_variant", "5′ UTR"),
        ("m_3utr", "3_prime_UTR_variant", "3′ UTR"),
    )
    for index, (axis_name, subset, title) in enumerate(mendelian_axes):
        panel = data[
            (data["dataset"] == "mendelian_traits") & (data["subset"] == subset)
        ]
        _scaling_plot_panel(
            axes[axis_name],
            panel,
            title=title,
            show_xlabel=index >= 3,
            show_ylabel=index in (0, 3),
        )

    sge_axes = (
        ("s_missense", "missense_variant", "Missense"),
        ("s_splicing", "splicing", "Splicing"),
    )
    for index, (axis_name, subset, title) in enumerate(sge_axes):
        panel = data[(data["dataset"] == "sge") & (data["subset"] == subset)]
        _scaling_plot_panel(
            axes[axis_name],
            panel,
            title=title,
            show_xlabel=True,
            show_ylabel=index == 0,
        )

    set_square_subplot_height(fig, axes.values(), SCALING_SUBPLOT_HEIGHT_PX)
    mendelian_rows = (
        tuple(axes[axis_name] for axis_name, *_ in mendelian_axes[:3]),
        tuple(axes[axis_name] for axis_name, *_ in mendelian_axes[3:]),
    )
    pack_horizontal_axis_columns(fig, mendelian_rows)
    sge_row = tuple(axes[axis_name] for axis_name, *_ in sge_axes)
    pack_horizontal_axes(fig, sge_row)
    center_axes_block(fig, sge_row, (axis for row in mendelian_rows for axis in row))
    freed_label_height = (
        plt.rcParams["font.size"]
        * REDUNDANT_LABEL_HEIGHT_FONT_SIZES
        / (fig.get_figheight() * 72.0)
    )
    for axis_name, *_ in (*mendelian_axes[3:], *sge_axes):
        position = axes[axis_name].get_position()
        axes[axis_name].set_position(
            (
                position.x0,
                position.y0 + freed_label_height,
                position.width,
                position.height,
            )
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=SCORING_PROTOCOL_COLORS[protocol],
            linestyle=SCORING_PROTOCOL_LINESTYLES[protocol],
        )
        for _score, _label, protocol in READOUTS
    ]
    labels = [label for _score, label, *_rest in READOUTS]
    fig.legend(
        handles,
        labels,
        title="Scoring protocol",
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.8,
    )
    # Dataset headers sit above their respective facet blocks. Their vertical
    # positions are derived from the live axes rather than hard-coded pixels.
    fig.draw_without_rendering()
    mendelian_top = max(axes[name].get_position().y1 for name, *_ in mendelian_axes)
    sge_top = max(axes[name].get_position().y1 for name, *_ in sge_axes)
    fig.text(0.02, mendelian_top + 0.012, "Mendelian", weight="bold")
    fig.text(0.02, sge_top + 0.012, "SGE", weight="bold")
    return fig


ANNOTATION_HEADROOM_SUBSETS = frozenset({"synonymous_variant", "3_prime_UTR_variant"})

ANNOTATION_HEADROOM_FRACTION = 0.3


def _training_loss_plot_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    *,
    title: str,
    add_annotation_headroom: bool,
    show_ylabel: bool,
) -> None:
    """Draw paired protocol fits and endpoint AUPRCs for one consequence."""
    assert set(data["score_type"]) == {score for score, *_ in READOUTS}
    marker = MODEL_FAMILY_MARKERS["marindna"]
    for index, (score_type, _label, protocol) in enumerate(READOUTS):
        series = data[data["score_type"] == score_type].sort_values("negative_training_loss")
        assert len(series) == 8
        assert series["negative_training_loss"].is_unique
        color = SCORING_PROTOCOL_COLORS[protocol]
        xs = series["negative_training_loss"].to_numpy(dtype=float)
        ys = series["value"].to_numpy(dtype=float) * 100.0
        ax.errorbar(
            xs,
            ys,
            yerr=series["se"] * 100.0,
            fmt="none",
            ecolor=color,
            alpha=COMPARISON_ERRORBAR_ALPHA,
            capsize=0,
            zorder=1,
        )
        ax.scatter(
            xs,
            ys,
            color=color,
            marker=marker,
            edgecolors=TEXT_COLOR,
            zorder=3,
        )
        slope, intercept = np.polyfit(xs, ys, 1)
        x_line = np.array([xs.min(), xs.max()])
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color=color,
            linestyle=SCORING_PROTOCOL_LINESTYLES[protocol],
            zorder=2,
        )
        correlation = float(np.corrcoef(xs, ys)[0, 1])
        assert np.isfinite(correlation)
        ax.text(
            0.04,
            0.96 - index * 0.16,
            f"$r$ =\u2009{correlation:.2f}".replace("-", "\N{MINUS SIGN}"),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=MATPLOTLIB_NOTE_SIZE,
            color=shade(color, SERIES_TEXT_SHADE),
        )

    ax.set_title(title)
    if show_ylabel:
        ax.set_ylabel("AUPRC (%)")
    ax.grid(False)
    ax.margins(x=0.08)
    if add_annotation_headroom:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax + (ymax - ymin) * ANNOTATION_HEADROOM_FRACTION)
    ax.set_box_aspect(1)


def plot_training_loss_vs_auprc(data: pd.DataFrame | None = None) -> Figure:
    """Plot AUPRC against negative smoothed training loss for both benchmarks."""
    if data is None:
        data = local_data.load_plot_csv("vep_by_sequence_likelihood")

    mosaic = [
        [
            "m_missense",
            "m_missense",
            "m_splicing",
            "m_splicing",
            "m_synonymous",
            "m_synonymous",
        ],
        ["m_promoter", "m_promoter", "m_5utr", "m_5utr", "m_3utr", "m_3utr"],
        [".", "s_missense", "s_missense", "s_splicing", "s_splicing", "."],
    ]
    fig, axes = plt.subplot_mosaic(
        mosaic,
        figsize=figsize(10.0, 9.2),
        gridspec_kw={"hspace": 0.52, "wspace": 0.16},
    )

    mendelian_axes = (
        ("m_missense", "missense_variant", "Missense"),
        ("m_splicing", "splicing", "Splicing"),
        ("m_synonymous", "synonymous_variant", "Synonymous"),
        ("m_promoter", "tss_proximal", "Promoter"),
        ("m_5utr", "5_prime_UTR_variant", "5′ UTR"),
        ("m_3utr", "3_prime_UTR_variant", "3′ UTR"),
    )
    assert tuple((subset, title) for _, subset, title in mendelian_axes) == tuple(
        MENDELIAN_SUBSETS
    )
    for index, (axis_name, subset, title) in enumerate(mendelian_axes):
        panel = data[
            (data["dataset"] == "mendelian_traits") & (data["subset"] == subset)
        ]
        _training_loss_plot_panel(
            axes[axis_name],
            panel,
            title=title,
            add_annotation_headroom=subset in ANNOTATION_HEADROOM_SUBSETS,
            show_ylabel=index in (0, 3),
        )

    sge_axes = (
        ("s_missense", "missense_variant", "Missense"),
        ("s_splicing", "splicing", "Splicing"),
    )
    assert tuple((subset, title) for _, subset, title in sge_axes) == tuple(SGE_SUBSETS)
    for index, (axis_name, subset, title) in enumerate(sge_axes):
        panel = data[(data["dataset"] == "sge") & (data["subset"] == subset)]
        _training_loss_plot_panel(
            axes[axis_name],
            panel,
            title=title,
            add_annotation_headroom=False,
            show_ylabel=index == 0,
        )

    set_square_subplot_height(fig, axes.values(), SCALING_SUBPLOT_HEIGHT_PX)
    mendelian_rows = (
        tuple(axes[axis_name] for axis_name, *_ in mendelian_axes[:3]),
        tuple(axes[axis_name] for axis_name, *_ in mendelian_axes[3:]),
    )
    # Loss tick labels are wider than the parameter ticks in Figure 12. Pack
    # their rendered bounds flush so the square axes themselves keep the same
    # column spacing in both figures.
    pack_horizontal_axis_columns(fig, mendelian_rows, gap_font_sizes=0.0)
    sge_row = tuple(axes[axis_name] for axis_name, *_ in sge_axes)
    pack_horizontal_axes(fig, sge_row)
    center_axes_block(fig, sge_row, (axis for row in mendelian_rows for axis in row))
    freed_label_height = (
        plt.rcParams["font.size"]
        * REDUNDANT_LABEL_HEIGHT_FONT_SIZES
        / (fig.get_figheight() * 72.0)
    )
    for axis_name, *_ in (*mendelian_axes[3:], *sge_axes):
        position = axes[axis_name].get_position()
        axes[axis_name].set_position(
            (
                position.x0,
                position.y0 + freed_label_height,
                position.width,
                position.height,
            )
        )

    handles = [
        Line2D(
            [0],
            [0],
            color=SCORING_PROTOCOL_COLORS[protocol],
            linestyle=SCORING_PROTOCOL_LINESTYLES[protocol],
        )
        for _score, _label, protocol in READOUTS
    ]
    labels = [label for _score, label, *_rest in READOUTS]
    fig.legend(
        handles,
        labels,
        title="Scoring protocol",
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        frameon=False,
        handletextpad=0.5,
        columnspacing=1.8,
    )

    fig.draw_without_rendering()
    mendelian_top = max(axes[name].get_position().y1 for name, *_ in mendelian_axes)
    sge_top = max(axes[name].get_position().y1 for name, *_ in sge_axes)
    fig.text(0.02, mendelian_top + 0.012, "Mendelian", weight="bold")
    fig.text(0.02, sge_top + 0.012, "SGE", weight="bold")
    # Use one full-width label per benchmark to keep the three-column grid readable.
    renderer = fig.canvas.get_renderer()
    for row in (mendelian_rows[1], sge_row):
        bounds = Bbox.union([ax.get_window_extent(renderer) for ax in row])
        tick_bottom = min(ax.xaxis.get_tightbbox(renderer).y0 for ax in row)
        x, y = fig.transFigure.inverted().transform(
            ((bounds.x0 + bounds.x1) / 2, tick_bottom - 3 * fig.dpi / 72)
        )
        fig.text(
            x, y, "Negative smoothed training loss", ha="center", va="top"
        )
    return fig


# Missense

MISSENSE_DATASET = "mendelian_traits"

SUBSET = "missense_variant"

MARIN = "MarinDNA"

EVO2 = "Evo 2"

FAMILIES = (MARIN, EVO2)

EVO2_MODELS: tuple[tuple[str, float], ...] = (
    ("evo2_1b_base", 1.0e9),
    ("evo2_7b", 7.0e9),
    ("evo2_40b", 40.0e9),
)


def _format_parameter_count(value: float, _position: int) -> str:
    """Compact labels for Matplotlib-selected log-scale parameter ticks."""
    if value >= 1e9:
        return f"{value / 1e9:g}B"
    if value >= 1e6:
        return f"{value / 1e6:g}M"
    return f"{value:g}"


def _plot_missense_readouts(
    ax: Axes, data: pd.DataFrame, families: tuple[str, ...]
) -> None:
    """Preserve the existing paired missense points and stored standard errors."""
    for family in families:
        family_key = "marindna" if family == MARIN else "evo2"
        marker = MODEL_FAMILY_MARKERS[family_key]
        for score_type, _label, protocol in READOUTS:
            series = data[
                (data["family"] == family) & (data["score_type"] == score_type)
            ].sort_values("params")
            expected = 8 if family == MARIN else len(EVO2_MODELS)
            assert len(series) == expected
            color = SCORING_PROTOCOL_COLORS[protocol]
            ax.plot(
                series["params"],
                series["value"] * 100.0,
                color=color,
                linestyle=SCORING_PROTOCOL_LINESTYLES[protocol],
                marker=marker,
                markeredgecolor=TEXT_COLOR,
                zorder=3,
            )
            ax.errorbar(
                series["params"],
                series["value"] * 100.0,
                yerr=series["se"] * 100.0,
                fmt="none",
                ecolor=color,
                alpha=COMPARISON_ERRORBAR_ALPHA,
                capsize=0,
                zorder=2,
            )

    ax.set_ylabel("AUPRC (%)")


def plot_missense(report_path: Path) -> Figure:
    """Sequence-loss scaling and paired Mendelian/SGE missense readouts."""
    results = local_data.load_plot_csv("smoothed_training_loss")
    mendelian = local_data.load_plot_csv("missense_readout_scaling")
    scaling = local_data.load_plot_csv("vep_by_model_size")
    sge = scaling[(scaling["dataset"] == "sge") & (scaling["subset"] == SUBSET)].copy()
    sge["family"] = MARIN
    assert set(sge["params"]) == set(results["params"])
    assert set(mendelian.loc[mendelian["family"] == MARIN, "params"]) == set(results["params"])

    fig, grid = plt.subplots(2, 2, figsize=figsize(6.5, 6.8))
    axes = list(grid.flat)[:3]
    _plot_smoothed_training_loss(axes[0], results, report_path)
    _plot_missense_readouts(axes[1], mendelian, FAMILIES)
    _plot_missense_readouts(axes[2], sge, (MARIN,))
    for ax, title in zip(axes, (
        "A  Training\n    loss", "B  Mendelian\n    missense", "C  SGE missense"
    ), strict=True):
        ax.set_title(title, loc="left", weight="bold", fontsize=MATPLOTLIB_BASE_SIZE)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(FuncFormatter(_format_parameter_count))
        ax.set_xlabel("Model parameters", labelpad=X_LABEL_PAD)
        ax.grid(False)
        ax.margins(x=0.04)
        ax.set_box_aspect(1)
    legend_ax = grid[1, 1]
    legend_ax.set_box_aspect(1)
    legend_ax.set_axis_off()
    fig.tight_layout(h_pad=1.3, w_pad=0.7)
    protocol_handles = [
        Line2D([0], [0], color=SCORING_PROTOCOL_COLORS[protocol],
               linestyle=SCORING_PROTOCOL_LINESTYLES[protocol], label=label)
        for _score, label, protocol in READOUTS
    ]
    family_handles = [
        Line2D([0], [0], color=NEUTRAL,
               marker=MODEL_FAMILY_MARKERS[key], markerfacecolor=NEUTRAL_FILL,
               markeredgecolor=TEXT_COLOR, linestyle="none", label=label)
        for key, label in (("marindna", "Marin DNA"), ("evo2", "Evo 2 (B only)"))
    ]
    protocol_legend = legend_ax.legend(
        handles=protocol_handles, title="Scoring method", loc="upper left",
        bbox_to_anchor=(0, 1.05), frameon=False, alignment="left",
        handlelength=1.6, handletextpad=0.5,
    )
    legend_ax.add_artist(protocol_legend)
    legend_ax.legend(
        handles=family_handles, title="Model family", loc="lower left",
        bbox_to_anchor=(0, -0.05), frameon=False, alignment="left",
        handlelength=1.6, handletextpad=0.5,
    )
    return fig


# Throughput

TEST_MODEL_FAMILY = {
    "Marin DNA 1B": "marin_dna",
    "Evo 2 40B": "evo2",
    "Evo 2 7B": "evo2",
    "Evo 2 1B base": "evo2",
    "GPN-Star-M": "GPN-Star-M",
    "AlphaGenome": "AlphaGenome",
}
TEST_DISPLAY = {"GPN-Star-M": "GPN-Star (M)", "AlphaGenome": "AlphaGenome 1"}


def reserved_readout_rows(summary, readout):
    if not summary.split.eq("test").all():
        raise ValueError("Expected the reserved test summary")
    rows = summary[summary.readout == readout]
    models = list(TEST_MODEL_FAMILY) if readout == "minus_llr_avg" else ["Marin DNA 1B", "Evo 2 40B"]
    expected = pd.MultiIndex.from_product([models, [MACRO_SUBSET, *SUBSET_ORDER]],
                                          names=["model", "subset"])
    rows = rows.set_index(["model", "subset"])
    if not rows.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or unexpected reserved-test class or model")
    return rows.loc[expected]


# AWS Price List, US East (N. Virginia), shared Linux On-Demand p5.48xlarge.
# Accessed 2026-11-30, SKU 3D4V8UAYEMB38GU2, eight H100s per instance.
# https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/20261124231417/us-east-1/index.csv
AWS_USD_PER_H100_HOUR = 55.04 / 8


def plot_throughput(summary, rates, *, usd_per_h100_hour=AWS_USD_PER_H100_HOUR) -> Figure:
    """Reserved-test predictive performance and estimated cost per million variants."""
    models = list(TEST_MODEL_FAMILY)
    readouts = (("minus_llr_avg", "llr", "Zero-shot"), ("probe_score", "probe", "Linear probe"))
    macro = {
        protocol: reserved_readout_rows(summary, readout).xs(MACRO_SUBSET, level="subset")
        for readout, protocol, _ in readouts
    }

    # One text column wide. The layout is in inches: model names, the bars,
    # then the two cost columns, under two rows of headings.
    width, left, bars_width = 3.28, .78, 1.26
    hours_right, cost_right = 2.68, 3.26
    heading, rule, subheading, top, bottom = .095, .17, .285, .38, .22
    bar_height, pair_gap, model_gap = .125, .015, .075

    # Bars stack downwards from the top of the axes, a model with a probe
    # result taking two. Each model's text sits at the middle of its bars.
    bars, centre = [], {}
    y = model_gap / 2
    for model in models:
        start = y
        for protocol in macro:
            if model in macro[protocol].index:
                bars.append((y + bar_height / 2, model, protocol))
                y += bar_height + pair_gap
        centre[model] = (start + y - pair_gap) / 2
        y += model_gap - pair_gap
    axes_height = y - model_gap / 2
    height = top + axes_height + bottom

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((left / width, bottom / height, bars_width / width, axes_height / height))
    x_max = 58
    ax.set(xlim=(0, x_max), ylim=(axes_height, 0), xticks=[0, 25, 50], yticks=[])
    ax.tick_params(axis="x", labelsize=6.5, length=2, pad=2)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_linewidth(.5)
    ax.spines["bottom"].set_bounds(0, 50)

    for y, model, protocol in bars:
        row = macro[protocol].loc[model]
        value, error = 100 * row.value, 100 * row.se
        marin = TEST_MODEL_FAMILY[model] == "marin_dna"
        ax.barh(y, value, height=bar_height,
                color=SCORING_PROTOCOL_COLORS[protocol],
                xerr=error, error_kw={"ecolor": TEXT_COLOR, "elinewidth": .7,
                                      "capsize": 1.5, "capthick": .7})
        ax.text(value + error + 1.5, y, f"{value:.1f}", ha="left", va="center_baseline",
                fontsize=6.5, weight="bold" if marin else "normal")

    def axes_x(inches: float) -> float:
        return (inches - left) / bars_width

    def figure_y(inches: float) -> float:
        return 1 - inches / height

    rate = rates.set_index("configuration").variants_per_h100_hour
    if not rate.index.is_unique:
        raise ValueError("Expected one H100 timing per configuration")
    rows = ax.get_yaxis_transform()
    for model in models:
        weight = "bold" if model == "Marin DNA 1B" else "normal"
        hours_text = cost_text = "—"
        if TEST_MODEL_FAMILY[model] in ("marin_dna", "evo2"):
            config = "Compiled BF16" if model == "Marin DNA 1B" else model
            gpu_hours = 1_000_000 / rate.loc[config]
            cost = gpu_hours * usd_per_h100_hour
            hours_text = f"{gpu_hours:.2f}" if gpu_hours < 10 else f"{gpu_hours:,.0f}"
            # Round estimated bills to dollars, tens or hundreds at this workload scale.
            quantum = 100 if cost >= 10_000 else 10 if cost >= 100 else 1
            cost_text = f"${round(cost / quantum) * quantum:,.0f}"
        for x, align, label in [(.02, "left", TEST_DISPLAY.get(model, model)),
                                (hours_right, "right", hours_text),
                                (cost_right, "right", cost_text)]:
            ax.text(axes_x(x), centre[model], label, transform=rows, ha=align,
                    va="center_baseline", fontsize=7, weight=weight, clip_on=False)

    cost_left = hours_right - .50
    for x_left, x_right, title in [(left, left + bars_width * 50 / x_max, "Macro-AUPRC (%)"),
                                   (cost_left, cost_right, "Per million variants")]:
        fig.text((x_left + x_right) / 2 / width, figure_y(heading), title,
                 ha="center", va="center", fontsize=7.5, weight="bold")
        fig.add_artist(Line2D([x_left / width, x_right / width], [figure_y(rule)] * 2,
                              transform=fig.transFigure, color="#b8b8b8", linewidth=.5))
    for x, align, title in [(.02, "left", "Model"), (hours_right, "right", "H100-hours"),
                            (cost_right, "right", "AWS cost")]:
        fig.text(x / width, figure_y(subheading), title, ha=align, va="center", fontsize=7)

    # The bars' subheading doubles as the colour key.
    swatch, x = .075, left
    for _, protocol, title in readouts:
        fig.add_artist(Rectangle((x / width, figure_y(subheading + swatch / 2)),
                                 swatch / width, swatch / height, transform=fig.transFigure,
                                 color=SCORING_PROTOCOL_COLORS[protocol], linewidth=0))
        fig.text((x + swatch + .035) / width, figure_y(subheading), title,
                 ha="left", va="center", fontsize=7)
        x += .59
    return fig


# Lineage

TOKENS_PER_STEP = 8192 * 256


@dataclass(frozen=True)
class OfflineRun:
    """One lineage stage and its existing HF-exported checkpoint steps."""

    mix: str
    index: int
    steps: tuple[int, ...]


RUNS: tuple[OfflineRun, ...] = (
    OfflineRun("uniform", 0, (10000, 20000, 25004)),
    OfflineRun("uniform_to_uniform_1", 18, (10000, 20000, 29579)),
    OfflineRun("exp135-zoonomia-m5.1", 24, (30000, 40000, 50000, 59158)),
    OfflineRun("exp135-zoonomia-m1", 20, (10000, 20000, 29579)),
    OfflineRun("exp135-zoonomia-m1.1", 26, (30000, 40000, 50000, 53243)),
    OfflineRun("exp135-zoonomia-m1.2", 28, (50000, 60000, 70000, 70991)),
    OfflineRun("exp135-zoonomia-m1.3", 30, (60000, 70000, 80000, 82823)),
    OfflineRun("exp135-zoonomia-m3", 22, (10000, 20000, 29578)),
    OfflineRun("exp135-zoonomia-m3.1", 25, (30000, 40000, 50000, 53238)),
    OfflineRun("exp135-zoonomia-m3.2", 27, (50000, 60000, 70000, 70983)),
    OfflineRun("exp135-zoonomia-m3.3", 29, (60000, 70000, 80000, 82813)),
)

BY_MIX = {run.mix: run for run in RUNS}

SHORT_NAMES = {
    "exp135-zoonomia-m5.1": "exp135-m5.1",
}

LINEAGES: tuple[tuple[str, str, str, str], ...] = (
    ("exp135-zoonomia-m5.1", "Staged", "tab:brown", "o"),
    ("exp135-zoonomia-m1.3", "Uniform", "tab:olive", "s"),
    ("exp135-zoonomia-m3.3", "Upstream-weighted", "tab:cyan", "^"),
)

MAIN_LINEAGES = tuple(lineage for lineage in LINEAGES if lineage[1] in {"Staged", "Uniform"})

PANELS: tuple[tuple[str, str], ...] = (
    ("missense_variant", "Missense"),
    ("splicing", "Splicing"),
    ("synonymous_variant", "Synonymous"),
    ("tss_proximal", "Promoter"),
    ("5_prime_UTR_variant", "5' UTR"),
    ("3_prime_UTR_variant", "3' UTR"),
    ("distal", "Distal"),
    ("non_coding_transcript_exon_variant", "ncRNA"),
)

ALL_SUBSETS = tuple(subset for subset, _label in PANELS)

MACRO_SUBSET = "_macro_avg_"

ALL_METRIC_SUBSETS = (*ALL_SUBSETS, MACRO_SUBSET)

WORLD_CONFIG = {
    "llr": ("metrics", "minus_llr_avg", "pooled AUPRC", "zero-shot LLR"),
    "probe": (
        "probe_metrics",
        "probe_score",
        "chromosome-weighted AUPRC",
        "linear probe",
    ),
}

# Physical geometry (inches). The supplementary histories fill one column.
MIXTURE_WIDTH = 3.28
HISTORY_HEIGHT = 4.78
MACRO_FILL = "#f1f1ef"
TRANSITION_STYLE = dict(color="#62666b", linestyle=(0, (3, 2)), linewidth=.7)
# Bar segments follow this order from left to right.
MIXTURE_REGIONS = tuple(
    (region, name, REGION_COLORS[region])
    for region, name in (
        ("cds", "CDS"),
        ("upstream", "Upstream"),
        ("downstream", "Downstream"),
        ("ncrna_exon", "ncRNA"),
        ("ccre_non_promoter", "Enhancer-region"),
    )
)


def _highlight_macro(ax: Axes) -> None:
    # The PDF export uses transparent axes backgrounds.
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                           facecolor=MACRO_FILL, edgecolor="none", zorder=-10))


def _mixture_schematic(canvas):
    """Show one complete sampling mixture per bar."""
    ax = canvas.add_axes([.015, 1 - .97 / HISTORY_HEIGHT, .97, .77 / HISTORY_HEIGHT],
                         xlim=(0, 1), ylim=(0, 4))
    ax.set_axis_off()
    bar_left, bar_width = .433, .55
    # Keep the rounded corners circular on the wide legend axes.
    corner_aspect = ax.get_data_ratio() * ax.bbox.width / ax.bbox.height
    for (leaf, name, color, marker), mid in zip(LINEAGES, (3, 1.53, .5), strict=True):
        ax.plot([.017, .039, .061], [mid] * 3, color=color, linewidth=.9,
                marker=marker, markersize=2.8, markevery=[1])
        ax.text(.078, mid, name, va="center", fontsize=7.1)
        run = local_data.BY_MIX[leaf]
        if name == "Staged":
            phases = [(mid + .40, "Before", local_data.BY_MIX[run.parent].weights),
                      (mid - .40, "After", run.weights)]
        else:
            phases = [(mid, "", run.weights)]
        bottom, top = phases[-1][0] - .43, phases[0][0] + .43
        ax.add_patch(FancyBboxPatch(
            (.002, bottom), .996, top - bottom, boxstyle="round,pad=0,rounding_size=.01",
            mutation_aspect=corner_aspect,
            facecolor="none", edgecolor="#c5c5c2", linewidth=.55,
        ))
        for y, phase, weights in phases:
            if phase:
                ax.text(.408, y, phase, ha="right", va="center", fontsize=6.6, color="#4f4f4f")
            left = bar_left
            for region, _, fill in MIXTURE_REGIONS:
                weight = weights.get(region, 0)
                if not weight:
                    continue
                width = bar_width * weight
                ax.add_patch(Rectangle((left, y - .32), width, .64,
                                       facecolor=fill, edgecolor="white", linewidth=.45))
                if region == "upstream":
                    label = "1/3" if weight == 1 / 3 else f"{weight:.0%}"
                    ax.text(left + width / 2, y, label, ha="center", va="center",
                            color=_annotation_color(mpl.colors.to_rgb(fill)),
                            fontsize=6, weight="bold")
                left += width
    canvas.legend([Patch(facecolor=color) for _, _, color in MIXTURE_REGIONS],
                  [name for _, name, _ in MIXTURE_REGIONS], loc="center", ncol=5,
                  bbox_to_anchor=(.5, 1 - 1.09 / HISTORY_HEIGHT),
                  frameon=False, fontsize=6.7, handlelength=.85, handleheight=.7,
                  handletextpad=.28, columnspacing=.55, borderpad=0)


def _mixture_canvas(width=MIXTURE_WIDTH, height=HISTORY_HEIGHT):
    apply_style()
    mpl.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
        "legend.fontsize": 7.2, "lines.linewidth": .8,
        "lines.markersize": 2.5, "axes.linewidth": .6,
    })
    return plt.figure(figsize=(width, height))


def _lineage_token_axis(data: pl.DataFrame) -> tuple[float, float]:
    """Shared horizontal limit and Staged transition (billions of input tokens)."""
    first = data["tokens"].min() / 1e9
    last = data["tokens"].max() / 1e9
    return last + .05 * (last - first), data["transition_tokens"].unique().item() / 1e9


def _plot_lineage_curves(ax: Axes, data: pl.DataFrame, subset: str, *, lineages=LINEAGES, **style) -> None:
    """Observed checkpoints joined without smoothing, with one SE on either side."""
    for leaf, name, color, marker in lineages:
        curve = data.filter((pl.col("lineage") == leaf) & (pl.col("subset") == subset)).sort("tokens")
        assert curve.height > 0, (leaf, subset)
        ax.errorbar(curve["tokens"].to_numpy() / 1e9, curve["value"].to_numpy() * 100,
                    yerr=curve["se"].to_numpy() * 100, color=color, marker=marker,
                    ecolor=color, capsize=0, zorder=3, label=name, **style)


def _draw_five_region_history(canvas, data, kind, *, panel_letter=""):
    """Draw the same physical block on either a Figure or a SubFigure."""
    metadata = data.select("transition_tokens", "score_type", "split").unique()
    assert metadata.height == 1
    transition, score_type, split = metadata.row(0)
    assert score_type == WORLD_CONFIG[kind][1] and split == "train"
    transition /= 1e9
    metric = "Pooled zero-shot AUPRC" if kind == "llr" else "Chromosome-weighted linear-probe AUPRC"
    canvas.text(.02, 1 - .15 / HISTORY_HEIGHT, panel_letter + metric,
                fontsize=8, weight="bold")
    _mixture_schematic(canvas)

    grid = canvas.add_gridspec(3, 3, left=.18, right=.95, bottom=.39 / HISTORY_HEIGHT,
                               top=3.45 / HISTORY_HEIGHT, wspace=.47, hspace=.45)
    # Every lineage figure uses this horizontal margin and these ticks, including zero.
    xmax, _ = _lineage_token_axis(data)
    axes = []
    for index, (subset, title) in enumerate(((MACRO_SUBSET, "Macro-average"), *PANELS)):
        ax = canvas.add_subplot(grid[index // 3, index % 3])
        axes.append(ax)
        if subset == MACRO_SUBSET:
            _highlight_macro(ax)
        _plot_lineage_curves(ax, data, subset)
        ax.axvline(transition, zorder=1, **TRANSITION_STYLE)
        ax.set_title(title.replace("'", "′"), pad=4)
        ax.set(xlim=(0, xmax), xticks=[0, 80, 160])
        # Autoscale each class on this readout's estimates and uncertainty.
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        ax.tick_params(labelbottom=index >= 6)
    for ax in axes[::3]:
        ax.set_ylabel("AUPRC (%)")
    axes[7].set_xlabel("Training input tokens (B)")


def plot_lineage(kind: str, data: pl.DataFrame | None = None) -> Figure:
    if data is None:
        name = "mixture_zero_shot_trajectories" if kind == "llr" else "mixture_probe_trajectories"
        data = local_data.load_plot_polars(name)
    fig = _mixture_canvas()
    _draw_five_region_history(fig, data, kind)
    return fig


# Heatmap

HEATMAP_CELL_ASPECT = 0.74

HEATMAP_SUBSET_DISPLAY: dict[str, str] = {
    "missense_variant": "Missense",
    "splicing": "Splicing",
    "5_prime_UTR_variant": "5' UTR",
    "tss_proximal": "Promoter",
    "non_coding_transcript_exon_variant": "ncRNA",
    "3_prime_UTR_variant": "3' UTR",
    "distal": "Distal",
    "synonymous_variant": "Synonymous",
}

SUBSET_ORDER = list(HEATMAP_SUBSET_DISPLAY)


def _annotation_color(rgba: tuple[float, ...]) -> str:
    """Choose the higher-contrast text colour using relative sRGB luminance."""
    rgb = np.asarray(rgba[:3])
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = linear @ [.2126, .7152, .0722]
    black_contrast = (luminance + .05) / .05
    white_contrast = 1.05 / (luminance + .05)
    return "black" if black_contrast >= white_contrast else "white"


def table_from_normalized(rows: pl.DataFrame) -> pd.DataFrame:
    """Convert normalized leaderboard rows to an AUPRC-percent heatmap table."""
    keep = [MACRO_SUBSET, *SUBSET_ORDER]
    selected = (
        rows.filter(pl.col("subset").is_in(keep))
        .with_columns(value=pl.col("value") * 100.0)
        .select(["method_display", "family", "subset", "value"])
    )
    duplicates = (
        selected.group_by(["method_display", "family", "subset"])
        .len()
        .filter(pl.col("len") != 1)
    )
    assert duplicates.height == 0, f"duplicate leaderboard cells:\n{duplicates}"
    pdf = selected.to_pandas()
    return pdf.pivot(
        index=["method_display", "family"], columns="subset", values="value"
    ).reindex(columns=keep)


def draw_mendelian_heatmap(ax: Axes, table: pd.DataFrame, norm: Normalize) -> None:
    """Draw the reserved-test values in Figure 2 model order."""
    display_names = [index[0] for index in table.index]
    families = [index[1] for index in table.index]
    column_labels = ["Macro-average", *HEATMAP_SUBSET_DISPLAY.values()]
    matrix = table[[MACRO_SUBSET, *SUBSET_ORDER]].to_numpy(dtype=float)
    n_rows, n_columns = matrix.shape

    # A fixed cell aspect keeps each model row the same height when paired
    # leaderboards contain different numbers of models.
    image = ax.imshow(matrix, cmap=HEATMAP_CMAP, norm=norm, aspect=HEATMAP_CELL_ASPECT)

    ax.set_xticks(np.arange(-0.5, n_columns), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="both", length=0, labelsize=7, pad=3)

    for row_index in range(n_rows):
        for column_index in range(n_columns):
            value = matrix[row_index, column_index]
            if not np.isfinite(value):
                continue
            ax.text(
                column_index,
                row_index,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color=_annotation_color(image.to_rgba(value)),
                fontweight="bold" if column_index == 0 else "normal",
            )

    ax.add_patch(
        Rectangle(
            (-0.5, -0.5),
            1,
            n_rows,
            fill=False,
            edgecolor="black",
            linewidth=1.2,
            zorder=5,
        )
    )
    ax.set_xticks(range(n_columns))
    ax.set_xticklabels(column_labels, rotation=40, ha="right", rotation_mode="anchor")
    ax.xaxis.get_major_ticks()[0].label1.set_fontweight("bold")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(display_names)
    for tick, family in zip(ax.get_yticklabels(), families, strict=True):
        if family == "marin_dna":
            tick.set_fontweight("bold")
    for spine in ax.spines.values():
        spine.set_visible(False)


# Leaderboard

ZERO_SHOT_DISPLAYS: frozenset[str] = frozenset(
    {
        "GPN-Star (M)",
        "exp135-1B-m5.1",
        "Evo 2 (40B)",
        "Evo 2 (7B)",
        "Evo 2 (1B base)",
    }
)

PROBE_DISPLAYS: frozenset[str] = frozenset(
    {
        "exp135-1B-m5.1",
        "Evo 2 (40B)",
        "Evo 2 (7B)",
        "Evo 2 (1B base)",
    }
)

DISPLAY_OVERRIDES: dict[str, str] = {
    "exp135-1B-m5.1": "MarinDNA 1B (Staged)",
}


def _table_for_displays(
    rows: pl.DataFrame,
    expected_displays: frozenset[str],
) -> pd.DataFrame:
    """Select and require the exact editorial model set for one panel."""
    table = table_from_normalized(rows)
    mask = table.index.get_level_values("method_display").isin(expected_displays)
    table = table[mask]
    actual_displays = frozenset(table.index.get_level_values("method_display"))
    assert actual_displays == expected_displays, (
        "leaderboard model set mismatch: "
        f"missing={sorted(expected_displays - actual_displays)}, "
        f"unexpected={sorted(actual_displays - expected_displays)}"
    )
    table.index = pd.MultiIndex.from_tuples(
        [
            (DISPLAY_OVERRIDES.get(display, display), family)
            for display, family in table.index
        ],
        names=table.index.names,
    )
    return table


def plot_mendelian_comparison() -> Figure:
    summary = local_data.load_plot_csv("mendelian_test_summary")
    panels = (("minus_llr_avg", "A  Zero-shot"), ("probe_score", "B  Linear probe"))
    tables = []
    for readout, _ in panels:
        rows = reserved_readout_rows(summary, readout)
        table = rows.value.unstack("subset", sort=False) * 100
        table.index = pd.MultiIndex.from_tuples(
            [(TEST_DISPLAY.get(model, model), TEST_MODEL_FAMILY[model]) for model in table.index],
            names=["method_display", "family"],
        )
        tables.append(table)

    # One text column wide. The layout is in inches, top to bottom: panel A,
    # panel B with the class labels, then the colour bar.
    width, left, right = 3.28, .86, .03
    cell_width = (width - left - right) / tables[0].shape[1]
    cell_height = cell_width * HEATMAP_CELL_ASPECT
    top, panel_gap, class_labels, bar_height, bottom = .18, .27, .68, .07, .24
    heights = [len(table) * cell_height for table in tables]
    height = top + sum(heights) + panel_gap + class_labels + bar_height + bottom
    fig = plt.figure(figsize=(width, height))

    def add_axes(y_top: float, axes_height: float) -> Axes:
        return fig.add_axes((left / width, 1 - (y_top + axes_height) / height,
                             (width - left - right) / width, axes_height / height))

    norm = Normalize(vmin=10, vmax=75)
    y_top = top
    for table, (_, title), axes_height in zip(tables, panels, heights, strict=True):
        ax = add_axes(y_top, axes_height)
        draw_mendelian_heatmap(ax, table, norm)
        ax.set_title(title, loc="left", weight="bold", fontsize=8.5, pad=3)
        y_top += axes_height + panel_gap
    fig.axes[0].tick_params(labelbottom=False)

    bar_ax = add_axes(y_top - panel_gap + class_labels, bar_height)
    bar = fig.colorbar(fig.axes[0].images[0], cax=bar_ax, orientation="horizontal",
                       ticks=[10, 20, 30, 40, 50, 60, 75])
    bar.outline.set_visible(False)
    bar_ax.tick_params(labelsize=7, length=2, pad=2)
    # Keep the end labels inside the bar so that 75 is not clipped at the edge.
    bar_ax.get_xticklabels()[0].set_ha("left")
    bar_ax.get_xticklabels()[-1].set_ha("right")
    bar_ax.set_ylabel("AUPRC (%)", rotation=0, ha="right", va="center", fontsize=7, labelpad=5)
    return fig


def plot_regional_probe_differences() -> Figure:
    summary = local_data.load_plot_csv("mendelian_test_summary")
    probes = reserved_readout_rows(summary, "probe_score").drop(MACRO_SUBSET, level="subset")
    marin = probes.loc["Marin DNA 1B"]
    evo = probes.loc["Evo 2 40B"]
    if not marin.n.equals(evo.n):
        raise ValueError("Reserved-test probe counts differ between models")
    counts = marin.n.sort_values(ascending=False)
    differences = (100 * (marin.value - evo.value)).loc[counts.index]
    labels = [HEATMAP_SUBSET_DISPLAY[name].replace("'", "′") for name in counts.index]
    regions = {
        "missense_variant": "cds",
        "splicing": "cds",
        "synonymous_variant": "cds",
        "5_prime_UTR_variant": "upstream",
        "tss_proximal": "upstream",
        "3_prime_UTR_variant": "downstream",
        "non_coding_transcript_exon_variant": "ncrna_exon",
        "distal": "ccre_non_promoter",
    }
    colors = [REGION_COLORS[regions[name]] for name in counts.index]
    y = np.arange(len(counts))

    fig, (composition, performance) = plt.subplots(2, 1, sharey=True, figsize=(3.28, 4.65))
    fig.subplots_adjust(left=.224, right=.98, top=.935, bottom=.10, hspace=.61)
    counts_bars = composition.barh(y, counts, height=.60, color=colors)
    composition.bar_label(counts_bars, labels=[f"{n:,}" for n in counts], padding=3, fontsize=8)
    composition.set_xlim(0, counts.max() * 1.23)
    composition.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    composition.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    composition.set_yticks(y, labels, fontsize=8.5)
    composition.set_ylim(len(y) - .5, -.5)
    composition.set_xlabel("Number of variants", fontsize=8.5)

    bars = performance.barh(y, differences, height=.60, color=colors)
    performance.bar_label(bars, labels=[f"{d:+.1f}".replace("-", "−") for d in differences],
                          padding=3, fontsize=8)
    performance.axvline(0, color=TEXT_COLOR, linewidth=.8)
    span = differences.max() - differences.min()
    low, high = differences.min() - .24 * span, differences.max() + .17 * span
    performance.set_xlim(low, high)
    for x, model in ((low / 2, "Evo 2 40B"), (high / 2, "Marin DNA 1B")):
        performance.text(x, 1.025, model, transform=performance.get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=8)
    performance.set_xlabel("AUPRC difference (percentage points)", fontsize=8.5)

    composition.set_title("Benchmark composition", fontsize=10, weight="bold", pad=4)
    performance.set_title("Relative linear-probe performance", fontsize=10, weight="bold",
                          y=1.16, pad=0)
    for ax in (composition, performance):
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        ax.tick_params(axis="x", labelsize=7.5, length=2.5, width=.5)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_linewidth(.5)
    return fig


# Balance


SCORE_TYPE = "minus_llr_avg"


def apply_style() -> None:
    """Apply the compact Open Athena blog style used by the draft."""
    mpl.rcParams.update(
        {
            **matplotlib_typography_rcparams(),
            "axes.edgecolor": TEXT_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "none",
            "axes.facecolor": "none",
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "legend.frameon": False,
            "savefig.facecolor": "none",
            "savefig.transparent": True,
        }
    )


# Only the balanced mixture is coloured. The other arms are greys, darker with
# more CDS, so that nothing here borrows a region or training-recipe colour.
TWO_REGION_CONDITIONS = (
    ("upstream_only", "Upstream only (100/0)", "0.75"),
    ("cds_only", "CDS only (0/100)", "0.25"),
    ("proportional", "Proportional (~22/78)", "0.5"),
    ("balanced", "Balanced (50/50)", "tab:red"),
)
TWO_REGION_PANELS = (
    ("tss_proximal", "Promoter"),
    ("missense_variant", "Missense"),
    ("two_class_mean", "Mean of both"),
)


def plot_two_region_trajectories(data: pl.DataFrame) -> Figure:
    apply_style()
    fig, grid = plt.subplots(2, 3, figsize=(6.78, 4.15), sharex=True, sharey="col")
    fig.subplots_adjust(left=.095, right=.983, top=.94, bottom=.19, wspace=.27, hspace=.32)
    exposures = np.arange(1000, 11001, 2000) * 8192 * 256
    for row, (method, readout) in enumerate([("minus_llr_avg", "Zero-shot"),
                                             ("probe_score", "Linear probe")]):
        for col, (subset, title) in enumerate(TWO_REGION_PANELS):
            ax = grid[row, col]
            panel = data.filter((pl.col("score_type") == method) & (pl.col("subset") == subset))
            for (arm, label, color), marker in zip(TWO_REGION_CONDITIONS, "os^D", strict=True):
                curve = panel.filter(pl.col("arm") == arm)
                if curve.is_empty():
                    continue
                # Leave a break wherever an intermediate probe checkpoint is unavailable.
                curve = pl.DataFrame({"tokens": exposures}).join(curve, on="tokens", how="left")
                ax.errorbar(exposures / 1e9, curve["value"].to_numpy() * 100,
                            yerr=curve["se"].to_numpy() * 100, label=label,
                            color=color, marker=marker, markersize=3,
                            linewidth=1, elinewidth=.8, capsize=1.5)
            if panel.is_empty():
                ax.text(.5, .5, "Probe unavailable", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8, color="0.35")
            if subset == "two_class_mean":
                _highlight_macro(ax)
                title = "Two-class mean"
            letter = "ABCDEF"[3 * row + col]
            ax.set_title(f"{letter}  {title}", loc="left", weight="bold", fontsize=9)
            ax.set(xlim=(0, 25), xticks=[0, 10, 20])
            ax.tick_params(labelsize=7, pad=2)
            if row == 1:
                ax.set_xlabel("Training input tokens (B)", fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{readout}\nAUPRC (%)", fontsize=8)
    for col, (subset, _) in enumerate(TWO_REGION_PANELS):
        values = data.filter(pl.col("subset") == subset)
        upper = max(50, 10 * np.ceil(10 * (values["value"] + values["se"]).max()))
        grid[0, col].set(ylim=(0, upper + 2), yticks=np.arange(0, upper + 1, 10))
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.5, frameon=False,
               title="Upstream/CDS sampling", title_fontsize=8, handlelength=1.4)
    return fig


NCRNA_SUBSET = "non_coding_transcript_exon_variant"
# Text width of the two-column page, so that fonts print at their nominal size.
HISTORIES_WIDTH = 6.78
HISTORIES_HEIGHT = 4.3
HISTORIES_NOTE = dict(fontsize=6.5, color="#4f4f4f")


def _lineage_phases(leaf: str, transition: float, end: float) -> list[tuple[float, float, dict]]:
    """Sampling weights over cumulative tokens, merging stages with one mixture."""
    chain = []
    mix: str | None = leaf
    while mix is not None:
        chain.append(local_data.BY_MIX[mix].weights)
        mix = local_data.BY_MIX[mix].parent
    final, *ancestors = chain
    if all(weights == final for weights in ancestors):
        return [(0, end, final)]
    # Only Staged changes mixture, once, at the exported transition coordinate.
    assert leaf == LINEAGES[0][0] and all(weights == ancestors[0] for weights in ancestors)
    return [(0, transition, ancestors[0]), (transition, end, final)]


def _mixture_note(weights: dict[str, float]) -> str:
    shares = set(weights.values())
    if len(shares) == 1:
        share = shares.pop()
        return f"{len(weights)} regions · {'1/3' if len(weights) == 3 else f'{share:.0%}'} each"
    assert set(weights) == {region for region, _, _ in MIXTURE_REGIONS}
    (other,) = {share for region, share in weights.items() if region != "upstream"}
    return f"Upstream {weights['upstream']:.0%} · other regions {other * 100:g}% each"


def _draw_training_histories(fig: Figure, data: pl.DataFrame, box: tuple[float, ...]) -> None:
    """Panel A: the sampled mixture of each lineage on the shared token axis.

    Bands divide each bar in proportion to the sampling weights. The horizontal
    extent is the cumulative exposure at the lineage's last plotted checkpoint.
    """
    left, bottom, width, height = box
    xmax, transition = _lineage_token_axis(data)
    label_width = 1.42
    # Vertical data units are inches, so bars keep their size if the panel moves.
    ax = fig.add_axes([(left + label_width) / HISTORIES_WIDTH, bottom / HISTORIES_HEIGHT,
                       (width - label_width) / HISTORIES_WIDTH, height / HISTORIES_HEIGHT],
                      xlim=(0, xmax), ylim=(0, height))
    names = fig.add_axes([left / HISTORIES_WIDTH, bottom / HISTORIES_HEIGHT,
                          label_width / HISTORIES_WIDTH, height / HISTORIES_HEIGHT],
                         xlim=(0, label_width), ylim=(0, height))
    names.set_axis_off()
    ax.spines["left"].set_visible(False)
    ax.set(yticks=[], xticks=range(0, 161, 40), xlabel="Training input tokens (B)")
    bar = .3
    # Each bar has its mixture above it. Staged also has the transition label below.
    for (leaf, name, color, marker), top in zip(MAIN_LINEAGES, (height - .26, height - 1.12),
                                                strict=True):
        end = data.filter(pl.col("lineage") == leaf)["tokens"].max() / 1e9
        middle = top - bar / 2
        names.plot([.04, .15, .26], [middle] * 3, color=color, linewidth=.9,
                   marker=marker, markersize=3, markevery=[1])
        names.text(.33, middle, name, va="center", fontsize=7.5)
        phases = _lineage_phases(leaf, transition, end)
        for start, stop, weights in phases:
            level = top
            for region, _, fill in MIXTURE_REGIONS:
                share = weights.get(region, 0) * bar
                if share:
                    ax.add_patch(Rectangle((start, level - share), stop - start, share,
                                           facecolor=fill, edgecolor="white", linewidth=.45))
                level -= share
            ax.text((start + stop) / 2 if len(phases) > 1 else start, top + .035,
                    _mixture_note(weights), va="bottom",
                    ha="center" if len(phases) > 1 else "left", **HISTORIES_NOTE)
        if len(phases) > 1:
            names.text(.33, middle - .14, "final Marin DNA 1B", va="center", **HISTORIES_NOTE)
            ax.plot([transition] * 2, [top - bar - .08, top + .02], clip_on=False,
                    zorder=4, **TRANSITION_STYLE)
            ax.text(transition, top - bar - .1, f"Recipe changed at {transition:.0f}B tokens",
                    ha="center", va="top", **HISTORIES_NOTE)
    fig.legend([Patch(facecolor=color) for _, _, color in MIXTURE_REGIONS],
               [name for _, name, _ in MIXTURE_REGIONS], loc="lower left", ncol=5,
               bbox_to_anchor=((left + .02) / HISTORIES_WIDTH, (bottom + height + .13) / HISTORIES_HEIGHT),
               frameon=False, fontsize=6.9, handlelength=.85, handleheight=.7,
               handletextpad=.3, columnspacing=.75, borderpad=0, borderaxespad=0)


def plot_training_histories(zero_shot: pl.DataFrame, ncrna: pl.DataFrame) -> Figure:
    """Mixture timelines, pooled zero-shot trajectories and both ncRNA readouts."""
    for data, score_types in ((zero_shot, {WORLD_CONFIG["llr"][1]}),
                              (ncrna, {WORLD_CONFIG["llr"][1], WORLD_CONFIG["probe"][1]})):
        assert set(data["score_type"]) == score_types and set(data["split"]) == {"train"}
    assert set(ncrna["subset"]) == {NCRNA_SUBSET} and ncrna["n"].n_unique() == 1
    checkpoints = ["lineage", "model_id", "tokens", "transition_tokens"]
    assert (ncrna.select(checkpoints).unique().sort(checkpoints)
            .equals(zero_shot.select(checkpoints).unique().sort(checkpoints)))
    fig = _mixture_canvas(HISTORIES_WIDTH, HISTORIES_HEIGHT)
    mpl.rcParams.update({"lines.linewidth": .9, "lines.markersize": 3})
    xmax, transition = _lineage_token_axis(zero_shot)

    def axes(left, bottom, width, height):
        return fig.add_axes([left / HISTORIES_WIDTH, bottom / HISTORIES_HEIGHT,
                             width / HISTORIES_WIDTH, height / HISTORIES_HEIGHT])

    def heading(x, y, label, **kwargs):
        fig.text(x / HISTORIES_WIDTH, y / HISTORIES_HEIGHT, label, fontsize=8, weight="bold",
                 va="baseline", **kwargs)

    def trajectory(ax, data, subset):
        _plot_lineage_curves(ax, data, subset, lineages=MAIN_LINEAGES)
        ax.axvline(transition, zorder=1, **TRANSITION_STYLE)
        ax.set(xlim=(0, xmax), xticks=[0, 80, 160])
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))

    top = HISTORIES_HEIGHT - .13
    heading(.04, top, "A  Training-data composition")
    _draw_training_histories(fig, zero_shot, (.04, 2.17, 3.9, 1.68))

    heading(4.07, top, "B  Zero-shot macro-average")
    macro = axes(4.52, 2.17, 2.18, 1.82)
    _highlight_macro(macro)
    trajectory(macro, zero_shot, MACRO_SUBSET)
    macro.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    macro.set(xlabel="Training input tokens (B)", ylabel="Pooled AUPRC (%)")
    # Panel A is the key to the lineages, so this space labels the dashed line.
    macro.annotate("Staged recipe\nchanged", xy=(transition, .12), xycoords=("data", "axes fraction"),
                   xytext=(16, 0), textcoords="offset points", ha="left", va="center",
                   arrowprops=dict(arrowstyle="-|>", mutation_scale=5, shrinkA=1.5, shrinkB=0,
                                   color=TRANSITION_STYLE["color"], linewidth=.6),
                   **HISTORIES_NOTE)

    # Lower row: three pooled zero-shot classes, then both ncRNA readouts side by side.
    width, height, bottom = .97, .93, .43
    lefts = [.45, 1.81, 3.17, 4.66, 5.73]
    labels = dict(PANELS)
    lower = []
    for letter, left, subset in zip("CDE", lefts, ("missense_variant", "3_prime_UTR_variant", "distal")):
        ax = axes(left, bottom, width, height)
        trajectory(ax, zero_shot, subset)
        ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.set_title(f"{letter}  {labels[subset]}".replace("'", "′"), loc="left", weight="bold", pad=4)
        lower.append(ax)
    for letter, left, kind, title in zip("FG", lefts[3:], ("llr", "probe"), ("Zero-shot", "Linear probe")):
        ax = axes(left, bottom, width, height)
        trajectory(ax, ncrna.filter(pl.col("score_type") == WORLD_CONFIG[kind][1]), NCRNA_SUBSET)
        # One scale for both readouts of the same variants.
        ax.set(ylim=(0, 75), yticks=[0, 25, 50, 75])
        ax.set_title(f"{letter}  {title}", loc="left", weight="bold", pad=4)
        lower.append(ax)
    lower[4].tick_params(labelleft=False)
    lower[0].set_ylabel("AUPRC (%)")
    lower[3].set_ylabel("AUPRC (%)")
    for first, last, label in ((0, 2, "Zero-shot · pooled AUPRC"),
                               (3, 4, "ncRNA · chromosome-weighted AUPRC")):
        start, stop = lefts[first] - .33, lefts[last] + width
        rule = bottom + height + .27
        fig.add_artist(Line2D([start / HISTORIES_WIDTH, stop / HISTORIES_WIDTH],
                              [rule / HISTORIES_HEIGHT] * 2, color="#c5c5c2", linewidth=.6))
        fig.text(start / HISTORIES_WIDTH, (rule + .05) / HISTORIES_HEIGHT, label,
                 va="bottom", fontsize=7.2, color="#4f4f4f")
        fig.text((lefts[first] + lefts[last] + width) / 2 / HISTORIES_WIDTH, .04 / HISTORIES_HEIGHT,
                 "Training input tokens (B)", ha="center", va="bottom")
    return fig


# Overview

OVERVIEW_TINT = 0.3


def overview_canvas(height):
    fig, ax = plt.subplots(figsize=(7, height / 100))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 700), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def overview_text(ax, x, y, value, size=14, color=TEXT_COLOR, align="left", bold=False):
    return ax.text(
        x,
        y,
        value,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
        weight="bold" if bold else "normal",
    )


def overview_arrow(ax, start, end, color=NEUTRAL, lw=1):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=10, lw=lw, color=color
        )
    )


def overview_box(ax, x, y, w, h, edge=NEUTRAL, fill="white", lw=0.8):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=5",
            edgecolor=edge,
            facecolor=fill,
            linewidth=lw,
        )
    )


def overview_region_box(ax, x, y, w, h, region):
    """A region is a tinted box in its colour; the label stays in text ink."""
    color = REGION_COLORS[region]
    overview_box(ax, x, y, w, h, edge=color, fill=tint(color, OVERVIEW_TINT), lw=1.2)


# Region names in the dataset inventory, mapped to the keys of REGION_COLORS.
PROVENANCE_REGION_KEYS = {
    "CDS": "cds",
    "Upstream": "upstream",
    "Downstream": "downstream",
    "Enhancer": "ccre_non_promoter",
    "ncRNA": "ncrna_exon",
}

# The two ways the training datasets were built: genome manifest, heading,
# description and regions.
OVERVIEW_COHORTS = (
    (
        "annotation_genomes.tsv",
        "animal genomes",
        "Species-specific gene annotations",
        ("cds", "upstream", "downstream"),
    ),
    (
        "projection_species.tsv",
        "mammalian genomes",
        "Conserved, annotated human regions\nprojected across species",
        ("ncrna_exon", "ccre_non_promoter"),
    ),
)


def load_dataset_provenance():
    """Available nucleotide tokens per region and the genome count of each cohort.

    Tokens are the released sequence counts times the window length, so they
    include reverse complements and overlapping windows, and exclude BOS.
    """
    source = local_data.ROOT.parent / "data/dataset_provenance"
    inventory = pd.read_csv(source / "training_datasets.csv")
    tokens = inventory.sequences * inventory.window_bp
    if not tokens.equals(inventory.nucleotide_tokens) or not inventory.region.is_unique:
        raise ValueError("Inconsistent dataset inventory")
    tokens = dict(zip(inventory.region.map(PROVENANCE_REGION_KEYS), tokens, strict=True))
    genomes = []
    for manifest, *_ in OVERVIEW_COHORTS:
        # The first column identifies the genome: an assembly or a species.
        identifiers = pd.read_csv(source / manifest, sep="\t").iloc[:, 0]
        if not identifiers.is_unique:
            raise ValueError(f"Repeated genome in {manifest}")
        genomes.append(len(identifiers))
    return tokens, tuple(genomes)


def plot_multispecies_training_sequences(tokens, genomes):
    """Available training datasets, and the sequences sampled from them.

    Every bar is on one scale. The bars show what is available for sampling,
    not the sampling weights, which are the subject of the mixture figure.
    """
    fig, ax = overview_canvas(284)
    names = {region: name for region, name, _ in MIXTURE_REGIONS}
    bar_left, bar_height = 165, 18
    scale = 214 / max(tokens.values())
    y = 18
    for count, (_, heading, description, regions) in zip(genomes, OVERVIEW_COHORTS, strict=True):
        overview_text(ax, 15, y, f"{count} {heading}", bold=True)
        y += 3
        for line in description.split("\n"):
            y += 16
            overview_text(ax, 15, y, line, size=12, color=NEUTRAL)
        y += 1
        for region in regions:
            y += 26
            width = tokens[region] * scale
            ax.add_patch(Rectangle((bar_left, y - bar_height / 2), width, bar_height,
                                   facecolor=REGION_COLORS[region], edgecolor="none"))
            overview_text(ax, 15, y, names[region])
            overview_text(ax, bar_left + width + 6, y, f"{tokens[region] / 1e9:.1f}B")
        y += 34
    y -= 6
    overview_text(ax, bar_left, y,
                  f"Available nucleotide tokens (~{sum(tokens.values()) / 1e9:.0f}B in total)", size=12)
    # All five datasets feed the mixture from which training sequences are drawn.
    top, bottom = 51, y - 16
    middle = (top + bottom) / 2
    ax.plot([440, 448, 448, 440], [top, top, bottom, bottom], color=NEUTRAL, lw=1)
    overview_arrow(ax, (448, middle), (495, middle))
    overview_text(ax, 590, 18, "Sample sequences from", align="center", bold=True)
    overview_text(ax, 590, 37, "training mixture", align="center", bold=True)
    # Each sampled sequence carries the colour of the region it came from.
    for offset, seq, region in zip(
        (-49, 0, 49), ("ACGTAC…", "GACTGA…", "TGCACT…"), ("cds", "ncrna_exon", "ccre_non_promoter")
    ):
        overview_region_box(ax, 505, middle + offset - 16.5, 170, 33, region)
        overview_text(ax, 590, middle + offset, seq, size=17, align="center")
    overview_text(ax, 590, y, "255 bases per example", size=12, align="center")
    return fig


def plot_next_base_prediction():
    fig, ax = overview_canvas(285)
    overview_text(
        ax,
        350,
        20,
        "Predict each base from preceding bases",
        size=15,
        align="center",
        bold=True,
    )
    # The two outputs take the colours of the scoring methods that use them.
    probabilities = SCORING_PROTOCOL_COLORS["llr"]
    representations = SCORING_PROTOCOL_COLORS["probe"]
    xs = [105, 160, 215, 270, 325]
    overview_text(ax, 12, 70, "Target", size=12, color=NEUTRAL)
    overview_text(ax, 12, 204, "Input", size=12, color=NEUTRAL)
    for x, inp, target in zip(
        xs, ("BOS", "A", "C", "G", "…"), ("A", "C", "G", "T", "…")
    ):
        overview_text(ax, x, 70, target, size=17, align="center", color=probabilities)
        overview_text(ax, x, 204, inp, size=15, align="center")
        overview_arrow(ax, (x, 187), (x, 160))
        overview_arrow(ax, (x, 115), (x, 88), color=probabilities)
    overview_box(ax, 68, 115, 297, 45, fill="0.95")
    overview_text(
        ax,
        216.5,
        137.5,
        "Qwen3-like causal Transformer",
        size=14,
        bold=True,
        align="center",
    )
    ax.plot([365, 410], [137.5, 137.5], color=NEUTRAL, lw=1)
    for y, color, label in (
        (100, probabilities, "Sequence\nprobabilities"),
        (177, representations, "Learned\nrepresentations"),
    ):
        ax.plot([410, 410], [137.5, y], color=color, lw=1.6, solid_capstyle="round")
        overview_arrow(ax, (410, y), (450, y), color=color, lw=1.6)
        # The label stays in text ink; the bar beside it carries the colour.
        ax.add_patch(Rectangle((457, y - 19), 4, 38, facecolor=color, edgecolor="none"))
        overview_text(ax, 468, y, label)
    overview_text(
        ax,
        216,
        232,
        "255 DNA bases + BOS = 256 tokens",
        size=12,
        color=NEUTRAL,
        align="center",
    )
    overview_text(
        ax,
        350,
        265,
        "DNA training, without variant-effect labels",
        size=13,
        align="center",
    )
    return fig


# Command-line interface and publication output

# Every figure is set in Lato and embeds it as TrueType. Matplotlib's default
# Type 3 embedding is unhinted, and looks rough on screen.
PAPER_STYLE = {
    "font.family": "Lato",
    "pdf.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Lato",
    "mathtext.it": "Lato:italic",
    "mathtext.bf": "Lato:bold",
    # Unused, but its default names a generic family that Matplotlib warns about.
    "mathtext.cal": "Lato:italic",
    **matplotlib_typography_rcparams(),
    "axes.spines.top": False,
    "axes.spines.right": False,
    **{
        key: TEXT_COLOR
        for key in (
            "text.color",
            "axes.labelcolor",
            "axes.edgecolor",
            "xtick.color",
            "ytick.color",
            "axes.titlecolor",
        )
    },
}

OVERVIEW_STYLE = {**PAPER_STYLE, "font.size": 14}


def _publish(staging: Path, output_dir: Path, filenames: list[str]) -> None:
    """Check the complete render before replacing any publication output."""
    for filename in filenames:
        if not (staging / filename).is_file():
            raise RuntimeError(f"Figure did not produce {filename}")
    for filename in filenames:
        (staging / filename).replace(output_dir / filename)


def render(
    output_dir: Path, name: str, draw, *, overview=False, reports=(), fixed_size=False
) -> None:
    """Render into a temporary directory and publish only after saving succeeds.

    ``draw(staging)`` returns a Figure and may write the named reports there.
    Every command has its own style context, including repeated CLI invocations.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(
            prefix=".render-", dir=output_dir
        ) as temporary:
            staging = Path(temporary)
            with mpl.rc_context():
                mpl.rcdefaults()
                mpl.rcParams.update(OVERVIEW_STYLE if overview else PAPER_STYLE)
                for font in Path("/usr/share/fonts/truetype/lato").glob("*.ttf"):
                    fontManager.addfont(font)
                # Matplotlib would otherwise substitute DejaVu Sans with only a warning.
                try:
                    fontManager.findfont("Lato", fallback_to_default=False)
                except ValueError as exc:
                    raise click.ClickException("The figures need the Lato font") from exc
                try:
                    figure = draw(staging)
                    options = (
                        {}
                        if overview
                        else {"bbox_inches": None if fixed_size else "tight", "transparent": True}
                    )
                    figure.savefig(
                        staging / f"{name}.pdf",
                        metadata={"CreationDate": None, "ModDate": None},
                        **options,
                    )
                    _publish(staging, output_dir, [f"{name}.pdf", *reports])
                finally:
                    plt.close("all")
    except (local_data.MissingData, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Built {name}")


def render_artwork(output_dir: Path, name: str, svg: bytes) -> None:
    """Convert SVG artwork to PDF."""
    # Slow to import, and only the SVG diagram needs them.
    import cairocffi
    from cairosvg.parser import Tree
    from cairosvg.surface import PDFSurface

    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".render-", dir=output_dir) as temporary:
        staging = Path(temporary)
        with (staging / f"{name}.pdf").open("wb") as out:
            surface = PDFSurface(Tree(bytestring=svg), out, dpi=96)
            # Cairo otherwise stamps the current time, so every build would differ.
            surface.cairo.set_metadata(
                cairocffi.PDF_METADATA_CREATE_DATE, "2000-01-01T00:00:00Z"
            )
            surface.finish()
        _publish(staging, output_dir, [f"{name}.pdf"])
    click.echo(f"Built {name}")


def _transfer_figure(draw, name) -> Figure:
    frame = local_data.load_plot_csv(name)
    params = sorted({int(p) for p in frame["params"].dropna().unique()})
    return draw(frame, palette(params), params)


def _loss_scaling_figure(staging: Path) -> Figure:
    results = local_data.load_plot_csv("sequence_loss_scaling_results")
    params = sorted({int(p) for p in results["params"].dropna().unique()})
    return plot_loss_scaling(
        local_data.load_plot_csv("sequence_loss_scaling_history"),
        results,
        palette(params),
    )


@click.group(chain=True)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=Path(__file__).resolve().parents[1] / "figures",
    show_default=True,
)
@click.pass_context
def cli(ctx: click.Context, output_dir: Path) -> None:
    """Generate paper figures by their manuscript filenames (without extension).

    Several names can be given; they are built in one process. Every figure
    is written as PDF. All data-driven plots use checked-in CSVs. Run
    process_data.py to refresh these from source measurements before rendering.
    """
    ctx.obj = output_dir


@cli.command("hyperparameter_transfer")
@click.pass_obj
def hyperparameter_transfer(output_dir: Path) -> None:
    """Transfer-validation loss versus learning rate, beta2, and epsilon."""
    render(
        output_dir,
        "hyperparameter_transfer",
        lambda _: _transfer_figure(plot_hyperparameter_transfer, "hyperparameter_transfer"),
    )


@cli.command("regional_hyperparameter_transfer")
@click.pass_obj
def regional_hyperparameter_transfer(output_dir: Path) -> None:
    """Hyperparameter transfer across genomic regions."""
    render(
        output_dir,
        "regional_hyperparameter_transfer",
        lambda _: _transfer_figure(plot_regional, "regional_hyperparameter_transfer"),
    )


@cli.command("sequence_loss_scaling")
@click.pass_obj
def sequence_loss_scaling(output_dir: Path) -> None:
    """Supplementary training loss trajectories."""
    render(
        output_dir,
        "sequence_loss_scaling",
        _loss_scaling_figure,
    )


@cli.command("vep_performance_vs_throughput")
@click.pass_obj
def vep_performance_vs_throughput(output_dir: Path) -> None:
    """Reserved-test VEP performance and estimated scoring costs."""
    render(
        output_dir,
        "vep_performance_vs_throughput",
        lambda _: plot_throughput(
            local_data.load_plot_csv("mendelian_test_summary"),
            local_data.load_plot_csv("h100_scoring_rates"),
        ),
        fixed_size=True,
    )


@cli.command("vep_by_model_size")
@click.pass_obj
def vep_by_model_size(output_dir: Path) -> None:
    """Paired endpoint AUPRC versus model size; reads bundled CSVs."""
    render(output_dir, "vep_by_model_size", lambda _: plot_scaling())


@cli.command("vep_by_sequence_likelihood")
@click.pass_obj
def vep_by_sequence_likelihood(output_dir: Path) -> None:
    """AUPRC versus negative smoothed training loss; reads bundled CSVs."""
    render(output_dir, "vep_by_sequence_likelihood", lambda _: plot_training_loss_vs_auprc())


@cli.command("missense_readout_scaling")
@click.pass_obj
def missense_readout_scaling(output_dir: Path) -> None:
    """Three-panel model scaling and variant prediction; reads bundled CSVs."""
    render(
        output_dir, "missense_readout_scaling",
        lambda staging: plot_missense(staging / "sequence_loss_scaling_fit.txt"),
        reports=("sequence_loss_scaling_fit.txt",),
    )


@cli.command("mixture_zero_shot_trajectories")
@click.pass_obj
def mixture_zero_shot_trajectories(output_dir: Path) -> None:
    """Mixture-lineage zero-shot trajectories; reads bundled CSVs."""
    render(output_dir, "mixture_zero_shot_trajectories", lambda _: plot_lineage("llr"), fixed_size=True)


@cli.command("mixture_probe_trajectories")
@click.pass_obj
def mixture_probe_trajectories(output_dir: Path) -> None:
    """Mixture-lineage probe trajectories; reads bundled CSVs."""
    render(output_dir, "mixture_probe_trajectories", lambda _: plot_lineage("probe"), fixed_size=True)


@cli.command("mendelian_comparison")
@click.pass_obj
def mendelian_comparison(output_dir: Path) -> None:
    """Reserved-test zero-shot and linear-probe heatmaps."""
    render(output_dir, "mendelian_comparison", lambda _: plot_mendelian_comparison(),
           fixed_size=True)


@cli.command("regional_probe_differences")
@click.pass_obj
def regional_probe_differences(output_dir: Path) -> None:
    """Reserved-test class counts and Marin-minus-Evo probe AUPRC differences."""
    render(output_dir, "regional_probe_differences", lambda _: plot_regional_probe_differences(),
           fixed_size=True)


@cli.command("two_region_trajectories")
@click.pass_obj
def two_region_trajectories(output_dir: Path) -> None:
    """Controlled two-region development trajectories from the archived evaluation summary."""
    render(output_dir, "two_region_trajectories",
           lambda _: plot_two_region_trajectories(local_data.load_two_region_trajectories()),
           fixed_size=True)


@cli.command("mixture_training_histories")
@click.pass_obj
def mixture_training_histories(output_dir: Path) -> None:
    """Five-region mixture timelines and selected trajectories from bundled CSVs."""
    render(
        output_dir,
        "mixture_training_histories",
        lambda _: plot_training_histories(*local_data.load_mixture_training_histories()),
        fixed_size=True,
    )


@cli.command("multispecies_training_sequences")
@click.pass_obj
def multispecies_training_sequences(output_dir: Path) -> None:
    """Training-dataset sizes from the pinned inventory, and sequence sampling."""
    render(
        output_dir,
        "multispecies_training_sequences",
        lambda _: plot_multispecies_training_sequences(*load_dataset_provenance()),
        overview=True,
    )


@cli.command("next_base_prediction")
@click.pass_obj
def next_base_prediction(output_dir: Path) -> None:
    """Next-base-prediction schematic."""
    render(
        output_dir,
        "next_base_prediction",
        lambda _: plot_next_base_prediction(),
        overview=True,
    )


@cli.command("variant_scoring_workflow")
@click.pass_obj
def variant_scoring_workflow(output_dir: Path) -> None:
    """Convert the authored variant-scoring workflow."""
    name = "variant_scoring_workflow"
    try:
        source = local_data.local_path(local_data.ROOT.parent / "figures" / f"{name}.svg")
    except (local_data.MissingData, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    render_artwork(output_dir, name, source.read_bytes())


@cli.command("dataset_timetree")
@click.pass_obj
def dataset_timetree(output_dir: Path) -> None:
    """Cohort time trees across animals and within mammals."""
    import plot_dataset_timetree

    tables = Path(os.getenv("FIGURE_TABLE_DIR", local_data.ROOT))
    render(output_dir, "dataset_timetree",
           lambda _: plot_dataset_timetree.plot(tables / "dataset_timetree.csv"),
           fixed_size=True)


if __name__ == "__main__":
    cli()

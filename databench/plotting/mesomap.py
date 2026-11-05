"""Mesomap plotters: envelopes, spectrograms, correlation matrices, flatmaps, parcellations and dorsal views.

The atlas they draw (region groups, atlas tables, registration geometry) lives in :mod:`databench.atlas`, which
imports no plotting; every name defined there is re-exported here, so ``from databench.plotting.mesomap import
ROI_GROUPS`` keeps working.
"""
from __future__ import annotations

from functools import lru_cache
from typing import (Callable, Dict, Iterable, List, Mapping, Sequence, TYPE_CHECKING,
                    Tuple)
import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from databench.atlas import (ATLAS_RES_MM, ATLAS_SHAPE_AP, ATLAS_SHAPE_ML, FRAME_SHAPE, GROUP_ORDER,  # noqa: F401
                             REGION_GROUPS, ROI_GROUPS, DorsalSegmentation, Parcellation, atlas_in_frame,
                             atlas_table_path, dorsal_orientation, dorsal_segmentation, group_blocks, label_outlines,
                             load_coords, load_outlines, load_parcellation, order_by_group, orient_dorsal,
                             orient_points, read_image, region_acronym, region_group, resample_to, roi_group)
from databench.plotting import style_axes


def plot_stacked_envelopes(t: np.ndarray, envs: Dict[str, np.ndarray], keys: Iterable[str],
                           band_lo: float, band_hi: float, ds: int = 10):
    keys = list(keys)
    fig = plt.figure(figsize=(12, 7))
    for i, k in enumerate(keys, start=1):
        ax = plt.subplot(len(keys), 1, i)
        ax.plot(t[::ds], envs[k][::ds], linewidth=1.0)
        ax.set_ylabel(k)
        if i < len(keys):
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Time (s)")
        style_axes(ax)
    plt.suptitle(
        f"2–5 Hz envelope (Hilbert amplitude), bandpass {band_lo:.0f}–{band_hi:.0f} Hz",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_spectrogram_panel(specs: Dict[str, tuple], keys: Iterable[str], fmax: float,
                           win_s: float, overlap_frac: float):
    keys = list(keys)
    fig = plt.figure(figsize=(12, 8))
    for i, k in enumerate(keys, start=1):
        f, tt, Sdb = specs[k]
        ax = plt.subplot(2, 2, i)
        ax.pcolormesh(tt, f, Sdb, shading="auto")
        ax.set_ylim(0, fmax)
        ax.set_title(k)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Hz")
        style_axes(ax)
    plt.suptitle(
        f"Spectrograms after 2–5 Hz bandpass (win={win_s:.1f}s, overlap={overlap_frac:.3f})",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    return fig

# ════════════════════════════════════════════════════════════════════════════
#  Group colours
# ════════════════════════════════════════════════════════════════════════════

# One palette family per functional group, so every figure in the repo colours
# Vis the same way.  Resolved lazily: importing this module must not touch the
# style registry.
GROUP_FAMILIES: Dict[str, str] = {
    "Vis": "Magenta", "SS": "Teal", "Mo": "Orange", "Aud": "Green",
    "RSP": "Purple", "Front": "Blue", "Other": "Brown",
}


@lru_cache(maxsize=4)
def group_colors(shade: int = 3) -> Dict[str, str]:
    """Functional group -> hex colour, from the active style's palette."""
    from databench.plotting.style.gsipe_v1 import swatch
    return {group: swatch(family, shade)
            for group, family in GROUP_FAMILIES.items()}


def region_colors(regions: Iterable[str], shade: int = 3) -> Dict[str, str]:
    """Region name -> the colour of its functional group."""
    palette = group_colors(shade)
    return {name: palette[region_group(name)] for name in regions}


# ════════════════════════════════════════════════════════════════════════════
#  Correlation maps
# ════════════════════════════════════════════════════════════════════════════

def correlation_scale(*matrices: np.ndarray,
                      diverging: bool | None = None) -> Tuple[object, float, float]:
    """``(cmap, vmin, vmax)`` shared by *matrices*, off-diagonal entries only.

    A matrix with no negative entry gets a sequential scale anchored at zero;
    one with a negative entry gets a diverging scale centred on zero, so the
    midpoint of the colour bar always means "no correlation".  Pass *diverging*
    to force either choice — do that when several panels must share a scale and
    only some of them go negative.
    """
    import matplotlib.pyplot as plt
    values = []
    for matrix in matrices:
        off = np.array(matrix, dtype=float, copy=True)
        np.fill_diagonal(off, np.nan)
        values.append(off)
    stacked = np.concatenate([v.ravel() for v in values])
    lowest = float(np.nanmin(stacked))
    highest = float(np.nanmax(stacked))
    if diverging is None:
        diverging = lowest < 0
    if diverging:
        limit = max(abs(lowest), abs(highest))
        return plt.cm.RdBu_r, -limit, limit
    return plt.cm.magma, 0.0, highest


def plot_correlation_matrix(ax, matrix: np.ndarray, *,
                            blocks: Sequence[Tuple[str, int, int]] | None = None,
                            tick_labels: Sequence[str] | None = None,
                            tick_colors: Sequence[str] | None = None,
                            cmap=None, vmin: float | None = None,
                            vmax: float | None = None,
                            mask_diagonal: bool = True,
                            min_block_for_label: int = 1,
                            rule_color: str = "white", rule_lw: float = 0.6,
                            fontsize: float | None = None,
                            title: str | None = None,
                            bad_color: str = "0.92"):
    """Draw a region x region correlation *matrix* and return the image.

    *matrix* is drawn in the order it is given — order it first with
    :func:`order_by_group` (or by module, or by any other key) and pass the
    matching :func:`group_blocks` output as *blocks* to rule the boundaries and
    label each run.

    Labelling has two modes.  With *blocks* alone, one label sits at the centre
    of each run and takes that group's colour; runs shorter than
    *min_block_for_label* are ruled but left unlabelled, which is what keeps a
    40-region matrix readable at panel size.  With *tick_labels* (one entry per
    row) every region is labelled instead, optionally coloured by
    *tick_colors*.

    The diagonal is masked by default: a region's correlation with itself is 1
    by construction and only compresses the colour scale.
    """
    from databench.plotting import font_size as _font_size
    shown = np.array(matrix, dtype=float, copy=True)
    if mask_diagonal:
        np.fill_diagonal(shown, np.nan)
    if cmap is None or vmin is None or vmax is None:
        auto_cmap, auto_vmin, auto_vmax = correlation_scale(shown)
        cmap = auto_cmap if cmap is None else cmap
        vmin = auto_vmin if vmin is None else vmin
        vmax = auto_vmax if vmax is None else vmax
    cmap = cmap.copy()
    cmap.set_bad(bad_color)
    image = ax.imshow(shown, cmap=cmap, vmin=vmin, vmax=vmax,
                      interpolation="nearest")

    size = fontsize if fontsize is not None else _font_size("annotation") - 1
    if tick_labels is not None:
        positions = np.arange(len(tick_labels))
        ax.set_xticks(positions)
        ax.set_yticks(positions)
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=size)
        ax.set_yticklabels(tick_labels, fontsize=size)
        if tick_colors is not None:
            for tick, color in zip(ax.get_xticklabels(), tick_colors):
                tick.set_color(color)
            for tick, color in zip(ax.get_yticklabels(), tick_colors):
                tick.set_color(color)
    elif blocks is not None:
        palette = group_colors()
        centres = [(first + last) / 2 for _, first, last in blocks]
        names = [name if last - first + 1 >= min_block_for_label else ""
                 for name, first, last in blocks]
        ax.set_xticks(centres)
        ax.set_yticks(centres)
        ax.set_xticklabels(names, rotation=90, fontsize=size)
        ax.set_yticklabels(names, fontsize=size)
        for tick, name in zip(ax.get_xticklabels() + ax.get_yticklabels(), names * 2):
            if name in palette:
                tick.set_color(palette[name])

    if blocks is not None:
        for _, _, last in list(blocks)[:-1]:
            ax.axhline(last + 0.5, color=rule_color, lw=rule_lw)
            ax.axvline(last + 0.5, color=rule_color, lw=rule_lw)

    ax.tick_params(length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title is not None:
        ax.set_title(title, fontsize=size + 1.5, pad=3)
    return image


# ════════════════════════════════════════════════════════════════════════════
#  Flatmaps
# ════════════════════════════════════════════════════════════════════════════

def _polygon_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def plot_flatmap(ax, face_of: Callable[[str], object] | Mapping[str, object], *,
                 outlines: "pd.DataFrame | None" = None,
                 label: bool = True, label_area_pctl: float = 45.0,
                 centroids: Mapping[str, Tuple[float, float]] | None = None,
                 empty_face: str = "white", edge_color: str = "0.25",
                 empty_edge_color: str = "0.8", linewidth: float = 0.6,
                 edge_of: Callable[[str], object] | None = None,
                 highlight_linewidth: float = 1.4,
                 fontsize: float | None = None, axis_labels: bool = True):
    """Fill every atlas region on a dorsal flatmap.

    *face_of* maps a region name to a face colour; a region it maps to ``None``
    is drawn as *empty_face*, which is how a figure shows "in the atlas, not
    measured here".  Regions above the *label_area_pctl* percentile of outline
    area are labelled with their acronym, so the small parcels do not collide.

    *edge_of* optionally gives a faced region its own outline colour, drawn at
    *highlight_linewidth* — that is how a map calls out a subset (seeds, a
    module, the regions a trace panel plots) without recolouring their fill.

    Returns the list of region names that were given a face.
    """
    import matplotlib.patheffects as pe
    from databench.plotting import font_size as _font_size

    table = load_outlines() if outlines is None else outlines
    polygons = {name: g.sort_values("k")[["ml_mm", "ap_mm"]].to_numpy()
                for name, g in table.groupby("region")}
    lookup = face_of if callable(face_of) else face_of.get
    areas = {name: _polygon_area(poly) for name, poly in polygons.items()}
    cut = float(np.percentile(list(areas.values()), label_area_pctl)) if areas else 0.0
    size = fontsize if fontsize is not None else _font_size("annotation") - 2.5

    faced: List[str] = []
    for name, poly in sorted(polygons.items()):
        face = lookup(name)
        if face is not None:
            faced.append(name)
        highlight = edge_of(name) if (edge_of is not None and face is not None) else None
        ax.fill(poly[:, 0], poly[:, 1],
                facecolor=face if face is not None else empty_face,
                edgecolor=(highlight if highlight is not None else
                           (edge_color if face is not None else empty_edge_color)),
                linewidth=highlight_linewidth if highlight is not None else linewidth,
                zorder=2 if face is not None else 1)
        if label and areas[name] >= cut:
            if centroids and name in centroids:
                cx, cy = centroids[name]
            else:
                cx, cy = poly[:, 0].mean(), poly[:, 1].mean()
            ax.text(cx, cy, region_acronym(name), fontsize=size, ha="center",
                    va="center", zorder=5,
                    color="0.1" if face is not None else "0.6",
                    path_effects=[pe.withStroke(linewidth=1.3, foreground="white")])

    ax.invert_yaxis()
    ax.set_aspect("equal")
    if axis_labels:
        ax.set_xlabel("ML (mm, − left / + right)")
        ax.set_ylabel("AP (mm, anterior → posterior)")
    return faced


def plot_parcellation(ax, parcellation: Parcellation, *,
                      colors: Mapping[str, str] | None = None,
                      face_of: Callable[[str], object] | None = None,
                      over_frame_alpha: float = 0.55,
                      outside_alpha: float = 0.18,
                      frame_cmap: str = "gray",
                      boundary_color: Tuple[float, float, float, float] =
                      (1.0, 1.0, 1.0, 0.75),
                      cortex_line: str = "white",
                      frame_edge: str = "0.35") -> str:
    """Draw *parcellation* into *ax*; return a one-line description of it.

    Regions are filled by functional group, or by *face_of* when given — a
    callable from region name to a face colour, which is how a map shows a
    per-region value on a colour scale; a region it maps to ``None`` is left
    unfilled, with its boundary still drawn.  Anything the cortex mask excludes
    is drawn at *outside_alpha*, so the cranial window's edge reads against the
    parcellation instead of being cropped away.  With a reference frame present
    the parcellation is drawn over it at *over_frame_alpha*, otherwise opaque.

    The exclusion is pixel-wise where a cortex mask image was found, and
    per-region where the source was the registration affine — there, the regions
    absent from the recording's ``regions_table`` are the ones the mask dropped.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    palette = group_colors() if colors is None else colors
    if face_of is None:
        face_of = lambda name: palette[region_group(name)]  # noqa: E731
    frame = parcellation.frame
    if frame is not None:
        ax.imshow(frame, cmap=frame_cmap, zorder=0)
    fill_alpha = over_frame_alpha if frame is not None else 1.0

    if parcellation.kind == "mask":
        mask, regions = parcellation.mask, parcellation.regions
        cortex = parcellation.cortex
        rgba = np.zeros(mask.shape + (4,))
        for row in regions.itertuples():
            selected = mask == row.mask_label
            face = face_of(row.acronym)
            if face is None or not selected.any():
                continue
            rgba[selected, :3] = to_rgb(face)
            rgba[selected, 3] = (fill_alpha if cortex is None else
                                 np.where(cortex[selected], fill_alpha,
                                          outside_alpha))
        ax.imshow(rgba, zorder=2, interpolation="nearest")

        edges = np.zeros(mask.shape, dtype=bool)
        edges[:-1, :] |= mask[:-1, :] != mask[1:, :]
        edges[:, :-1] |= mask[:, :-1] != mask[:, 1:]
        boundary = np.zeros(mask.shape + (4,))
        boundary[edges] = boundary_color
        ax.imshow(boundary, zorder=3, interpolation="nearest")

        if cortex is not None:
            ax.contour(cortex.astype(float), [0.5], colors=cortex_line,
                       linewidths=0.8, zorder=4)
        ax.set_xlim(-0.5, mask.shape[1] - 0.5)
        ax.set_ylim(mask.shape[0] - 0.5, -0.5)
        ax.set_aspect("equal")
        return (f"{len(regions)} parcels" +
                ("" if cortex is None else ", cortex mask outlined"))

    if parcellation.kind == "affine":
        outlines, inside = parcellation.outlines, parcellation.inside
        for name, poly in outlines.groupby("region"):
            poly = poly.sort_values("k")
            kept = name in inside
            face = face_of(name)
            ax.fill(poly["xi"], poly["yi"], facecolor="none" if face is None else face,
                    alpha=fill_alpha if kept else outside_alpha,
                    edgecolor="white" if kept else "none", lw=0.35,
                    zorder=3 if kept else 2)
        height, width = parcellation.shape
        ax.add_patch(plt.Rectangle((0, 0), width, height, fill=False,
                                   edgecolor=frame_edge, lw=0.7,
                                   ls=(0, (3, 2)), zorder=5))
        ax.set_xlim(-75, width + 75)
        ax.set_ylim(height + 75, -75)
        ax.set_aspect("equal")
        return f"{len(inside)} regions in mask"

    return "no parcellation on this machine"


def _traced(selected: np.ndarray, sigma: float):
    """Matplotlib path around the True pixels of *selected*, smoothed by a Gaussian of *sigma* pixels; None if empty."""
    from contourpy import contour_generator
    from matplotlib.path import Path as MplPath
    from scipy.ndimage import gaussian_filter

    pad = int(np.ceil(4 * sigma)) + 1                       # zero border: every contour closes
    smooth = gaussian_filter(np.pad(selected.astype(float), pad), sigma, mode="constant")
    points, codes = contour_generator(z=smooth, fill_type="OuterCode").filled(0.5, np.inf)
    return MplPath(np.concatenate(points) - pad, np.concatenate(codes)) if points else None


def _window_frame(ax, seg: DorsalSegmentation, area: np.ndarray, *, sigma: float, edge_color: str,
                  line_width: float, percentiles: Tuple[float, float]):
    """Draw the reference frame inside *area* and *area*'s smoothed edge; return the edge patch."""
    from matplotlib.patches import PathPatch

    edge = ax.add_patch(PathPatch(_traced(area, sigma), facecolor="none", edgecolor=edge_color,
                                  lw=line_width, zorder=4))
    if seg.frame is not None:
        low, high = np.percentile(seg.frame[area], percentiles)
        ax.imshow(seg.frame, cmap="gray", vmin=low, vmax=high, interpolation="lanczos", zorder=1).set_clip_path(edge)
    return edge


def plot_window_circle(ax, circle: Tuple[float, float, float], *, color: str = "black", line_width: float = 0.6,
                       linestyle=(0, (4, 2)), zorder: int = 6):
    """Draw a cranial-window circle (x0, y0, r), as from :func:`databench.atlas.fit_window_circle`, unfilled."""
    x0, y0, r = circle
    return ax.add_patch(plt.Circle((x0, y0), r, fill=False, edgecolor=color, lw=line_width, ls=linestyle,
                                   zorder=zorder, clip_on=False))


def plot_mask_view(ax, seg: DorsalSegmentation, *, face_of: Callable[[str], object] | None = None,
                   fill_alpha: float = 0.4, labels: bool = True, fontsize: float = 4.5, line_color: str = "white",
                   line_width: float = 0.5, edge_color: str = "0.35", sigma: float = 1.5,
                   highlight: Iterable[str] = (), highlight_color: str = "black",
                   percentiles: Tuple[float, float] = (1.0, 99.5), window_circle: bool = True) -> None:
    """The parcels inside the cortex mask (:attr:`DorsalSegmentation.window`) over the reference frame, as
    smoothed vector outlines; everything is clipped to the smoothed edge of the parcels' area within the mask.

    Each parcel is its label's pixels smoothed with a Gaussian of *sigma* pixels and traced at half height,
    filled by *face_of* (region name to colour; default the functional-group palette) at *fill_alpha*.
    With *labels*, each parcel carries its acronym (hemisphere prefix dropped) at its most interior pixel.
    Parcels named in *highlight* are outlined in *highlight_color* at three times *line_width*.
    With *window_circle*, the cranial window (:attr:`DorsalSegmentation.window_circle`) is drawn dashed.
    """
    import matplotlib.patheffects as path_effects
    from matplotlib.patches import PathPatch
    from scipy.ndimage import distance_transform_edt

    palette = group_colors()
    if face_of is None:
        face_of = lambda name: palette.get(region_group(name), "0.6")  # noqa: E731
    window = seg.window & (seg.labels > 0)
    edge = _window_frame(ax, seg, window, sigma=sigma, edge_color=edge_color, line_width=line_width * 1.5,
                         percentiles=percentiles)
    for label, name in seg.names.items():
        selected = seg.labels == label
        visible = selected & window
        path = _traced(selected, sigma)
        if path is None or not visible.any():
            continue
        face = face_of(name)
        patches = [] if face is None else [PathPatch(path, facecolor=face, alpha=fill_alpha, lw=0, zorder=2)]
        patches.append(PathPatch(path, facecolor="none", edgecolor=line_color, lw=line_width, zorder=3))
        if name in highlight:
            patches.append(PathPatch(path, facecolor="none", edgecolor=highlight_color, lw=line_width * 3, zorder=5))
        for patch in patches:
            ax.add_patch(patch).set_clip_path(edge)
        if labels:
            depth = distance_transform_edt(np.pad(visible, 1))[1:-1, 1:-1]
            row, col = np.unravel_index(np.argmax(depth), depth.shape)
            ax.text(col, row, region_acronym(name), ha="center", va="center", fontsize=fontsize, color="black",
                    zorder=6, path_effects=[path_effects.withStroke(linewidth=1.2, foreground="white", alpha=0.8)])
    rows, cols = np.nonzero(window)
    low_x, high_x, low_y, high_y = cols.min() - 4, cols.max() + 4, rows.min() - 4, rows.max() + 4
    if window_circle:
        x0, y0, r = seg.window_circle
        plot_window_circle(ax, (x0, y0, r), color=edge_color, line_width=line_width * 1.5)
        low_x, high_x = min(low_x, x0 - r - 4), max(high_x, x0 + r + 4)
        low_y, high_y = min(low_y, y0 - r - 4), max(high_y, y0 + r + 4)
    ax.set_xlim(low_x, high_x)
    ax.set_ylim(high_y, low_y)
    ax.set_aspect("equal")
    ax.set_axis_off()


def plot_atlas_view(ax, seg: DorsalSegmentation, *, face_of: Callable[[str], object] | None = None,
                    fill_alpha: float = 0.3, line_color: str = "0.55", line_width: float = 0.35,
                    edge_color: str = "black", field_color: str = "0.35", sigma: float = 1.5,
                    percentiles: Tuple[float, float] = (1.0, 99.5), window_circle: bool = True) -> None:
    """The full dorsal atlas with the recording placed on it: the camera field (dashed) and the cortex mask
    (:attr:`DorsalSegmentation.window`), inside which the reference frame is shown.

    Atlas regions are filled by *face_of* (region name to colour; default the functional-group palette) at
    *fill_alpha* and outlined in *line_color*. With *window_circle*, the cranial window
    (:attr:`DorsalSegmentation.window_circle`) is drawn dashed. Needs the parcellation's registration affine.
    """
    if seg.atlas is None:
        raise ValueError("plot_atlas_view needs a parcellation with a registration affine")
    palette = group_colors()
    if face_of is None:
        face_of = lambda name: palette.get(region_group(name), "0.6")  # noqa: E731
    for name, polygon in seg.atlas.groupby("region"):
        xy = polygon.sort_values("k")[["xi", "yi"]].to_numpy()
        face = face_of(name)
        ax.add_patch(plt.Polygon(xy, closed=True, facecolor="none" if face is None else face, alpha=fill_alpha,
                                 lw=0, zorder=0))
        ax.add_patch(plt.Polygon(xy, closed=True, facecolor="none", edgecolor=line_color, lw=line_width, zorder=2))
    _window_frame(ax, seg, seg.window, sigma=sigma, edge_color=edge_color, line_width=line_width * 3,
                  percentiles=percentiles)
    ax.add_patch(plt.Polygon(seg.field, closed=True, fill=False, edgecolor=field_color, lw=line_width * 2,
                             ls=(0, (3, 2)), zorder=5))
    if window_circle:
        plot_window_circle(ax, seg.window_circle, color=edge_color, line_width=line_width * 2)
    xy = np.vstack([seg.atlas[["xi", "yi"]].to_numpy(), seg.field])
    pad = 0.02 * np.ptp(xy, axis=0).max()
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].max() + pad, xy[:, 1].min() - pad)
    ax.set_aspect("equal")
    ax.set_axis_off()

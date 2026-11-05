"""The mesomap atlas without drawing: region groups, atlas tables and registration geometry.

Region names carry a hemisphere prefix (``L_``/``R_``) and an Allen acronym. :data:`REGION_GROUPS` sorts those
acronyms into the functional groups a mesomap figure labels (visual, somatosensory, motor, auditory, retrosplenial,
frontal), and :func:`order_by_group` / :func:`group_blocks` turn a set of region names into grouped rows for a heatmap
axis. :data:`ROI_GROUPS` / :func:`roi_group` are the narrower motor, somatosensory, visual and retrosplenial groups that
analyses average parcels into. :func:`load_outlines` / :func:`load_coords` read the dorsal atlas tables;
:func:`load_parcellation`, :func:`atlas_in_frame` and :func:`dorsal_segmentation` place the atlas in a recording's
frame.

Nothing here imports ``matplotlib.pyplot``; :mod:`databench.plotting.mesomap` draws these objects and re-exports
every name defined here.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, TYPE_CHECKING, Tuple

import numpy as np

if TYPE_CHECKING:
    import pandas as pd


# ── Functional groups ──────────────────────────────────────────────────────
# Acronyms are listed rather than matched by prefix: "VISC" (visceral) starts
# with "VIS" but is not a visual area, and "SSp-un" is somatosensory while
# "SSs" is a separate acronym.  Groups are drawn in this order.
REGION_GROUPS: Dict[str, Tuple[str, ...]] = {
    "Vis":   ("VISa", "VISal", "VISam", "VISl", "VISli", "VISp", "VISpl",
              "VISpm", "VISpor", "VISrl"),
    "SS":    ("SSp-bfd", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr", "SSp-ul",
              "SSp-un", "SSs"),
    "Mo":    ("MOp", "MOs"),
    "Aud":   ("AUDd", "AUDp", "AUDpo", "AUDv"),
    "RSP":   ("RSPagl", "RSPd", "RSPv"),
    "Front": ("FRP", "ACAd", "PL"),
    "Other": ("TEa", "VISC"),
}
GROUP_ORDER: Tuple[str, ...] = tuple(REGION_GROUPS)
_GROUP_BY_ACRONYM: Dict[str, str] = {
    acronym: group for group, acronyms in REGION_GROUPS.items()
    for acronym in acronyms
}

# Functional ROI groups that analyses average parcels into (hemispheres
# pooled).  Unlike REGION_GROUPS they do not cover every acronym: auditory,
# frontal and "Other" areas, and VISli / VISpl / VISpor, belong to no group.
ROI_GROUPS: Dict[str, Tuple[str, ...]] = {
    "Motor":          ("MOp", "MOs"),
    "Somatosensory":  ("SSp-bfd", "SSp-ll", "SSp-m", "SSp-n", "SSp-tr",
                       "SSp-ul", "SSp-un", "SSs"),
    "Visual primary": ("VISp",),
    "Visual higher":  ("VISa", "VISal", "VISam", "VISl", "VISpm", "VISrl"),
    "Retrosplenial":  ("RSPagl", "RSPd", "RSPv"),
}
_ROI_GROUP_BY_ACRONYM: Dict[str, str] = {
    acronym: group for group, acronyms in ROI_GROUPS.items()
    for acronym in acronyms
}


def region_acronym(region: str) -> str:
    """Allen acronym of a mesomap region name, without its hemisphere prefix.

    ``"L_SSp-bfd"`` -> ``"SSp-bfd"``.  Names with no prefix pass through.
    """
    prefix, sep, rest = region.partition("_")
    return rest if sep and prefix in ("L", "R") else region


def region_group(region: str) -> str:
    """Functional group of a mesomap region — a key of :data:`REGION_GROUPS`.

    Acronyms absent from the table are grouped as ``"Other"``.
    """
    return _GROUP_BY_ACRONYM.get(region_acronym(region), "Other")


def roi_group(region: str) -> str | None:
    """Functional ROI group of a mesomap region — a key of :data:`ROI_GROUPS` — or None.

    ``"L_SSp-bfd"`` -> ``"Somatosensory"``; ``"R_AUDp"`` -> None.
    """
    return _ROI_GROUP_BY_ACRONYM.get(region_acronym(region))


def order_by_group(regions: Iterable[str],
                   rank: Mapping[str, float] | Callable[[str], float] | None = None
                   ) -> List[str]:
    """*regions* sorted into :data:`GROUP_ORDER` blocks.

    Within a group, regions are ordered by *rank* — a mapping or callable from
    region name to a sort key — and by name when *rank* is omitted.
    """
    regions = list(regions)
    if rank is None:
        within = lambda region: region                      # noqa: E731
    elif callable(rank):
        within = rank
    else:
        within = lambda region: rank.get(region, 0.0)       # noqa: E731
    return sorted(regions,
                  key=lambda region: (GROUP_ORDER.index(region_group(region)),
                                      within(region)))


def group_blocks(regions: Sequence[str]) -> List[Tuple[str, int, int]]:
    """``(group, first_index, last_index)`` for each run of one group.

    Takes the output of :func:`order_by_group`; the indices are row positions
    in that sequence, so a heatmap can centre a label on each block and rule a
    line between them.
    """
    blocks: List[Tuple[str, int, int]] = []
    for index, region in enumerate(regions):
        group = region_group(region)
        if blocks and blocks[-1][0] == group:
            blocks[-1] = (group, blocks[-1][1], index)
        else:
            blocks.append((group, index, index))
    return blocks


# ════════════════════════════════════════════════════════════════════════════
#  Atlas tables
# ════════════════════════════════════════════════════════════════════════════
# ``analysis_scripts/oscillations/build-mesomap-coords.py`` writes the two tables these
# loaders read.  They are looked for in $DATABENCH_ATLAS_DIR, then in this
# package's ``data/`` directory, then in the analysis_scripts checkout, so a
# checkout works untouched and an installed copy can carry its own.

_ATLAS_FILES = {"outlines": "mesomap_region_outlines.csv",
                "coords": "mesomap_region_coords.csv"}


def _atlas_dirs() -> List[Path]:
    import os
    here = Path(__file__).resolve()
    candidates = [os.environ.get("DATABENCH_ATLAS_DIR"),
                  here.parent / "data",
                  here.parents[1] / "analysis_scripts" / "oscillations"]
    return [Path(d) for d in candidates if d]


def atlas_table_path(kind: str) -> Path:
    """Path of the ``"outlines"`` or ``"coords"`` atlas table.

    Raises :class:`FileNotFoundError` naming every directory searched, so a
    missing table says how to fix itself.
    """
    if kind not in _ATLAS_FILES:
        raise KeyError(f"kind must be one of {sorted(_ATLAS_FILES)}, got {kind!r}")
    searched = _atlas_dirs()
    for directory in searched:
        candidate = directory / _ATLAS_FILES[kind]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{_ATLAS_FILES[kind]} not found in " +
        ", ".join(str(d) for d in searched) +
        ". Build it with analysis_scripts/oscillations/build-mesomap-coords.py, or set "
        "$DATABENCH_ATLAS_DIR.")


@lru_cache(maxsize=4)
def load_outlines(path: str | None = None) -> "pd.DataFrame":
    """Region boundary polygons — columns ``region, k, ml_mm, ap_mm``."""
    import pandas as pd
    return pd.read_csv(path or atlas_table_path("outlines"))


@lru_cache(maxsize=4)
def load_coords(path: str | None = None) -> "pd.DataFrame":
    """Region centroids — columns ``region, acronym, hemisphere, ap_mm, ml_mm``."""
    import pandas as pd
    return pd.read_csv(path or atlas_table_path("coords"))


# ════════════════════════════════════════════════════════════════════════════
#  Parcellation in the recording's own frame
# ════════════════════════════════════════════════════════════════════════════

FRAME_SHAPE: Tuple[int, int] = (512, 512)
ATLAS_SHAPE_AP = 1320            # CCF dorsal projection at 10 µm
ATLAS_SHAPE_ML = 1140
ATLAS_RES_MM = 0.01


@dataclass
class Parcellation:
    """How one recording's cortical parcellation is drawn in its own frame.

    ``kind`` is ``"mask"`` when the mesomap label image was found on disk —
    already in frame pixels, and the most faithful source — ``"affine"`` when
    only the registration affine was available and the atlas outlines had to be
    warped in, and ``"none"`` when neither was.
    """
    kind: str
    mask: np.ndarray | None = None
    regions: "pd.DataFrame | None" = None
    cortex: np.ndarray | None = None
    frame: np.ndarray | None = None
    outlines: "pd.DataFrame | None" = None
    inside: set | None = None
    shape: Tuple[int, int] = FRAME_SHAPE
    source: str = ""
    affine: np.ndarray | None = None      # atlas-to-frame registration, when the dataset stores it

    @property
    def n_regions(self) -> int:
        if self.kind == "mask":
            return 0 if self.regions is None else len(self.regions)
        return 0 if self.inside is None else len(self.inside)


def read_image(path: "Path | str | None") -> np.ndarray | None:
    """Load *path* as an array, or return None when it is not on this machine."""
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        return np.asarray(tifffile.imread(path))
    from PIL import Image
    return np.asarray(Image.open(path).convert("L"))


def resample_to(image: np.ndarray | None,
                shape: Tuple[int, int]) -> np.ndarray | None:
    """*image* on the pixel grid *shape*, by nearest neighbour.

    Panel layers are written by different tools at whatever size each chose;
    putting them on one grid before drawing is what makes them co-register.
    """
    if image is None or tuple(image.shape[:2]) == tuple(shape):
        return image
    rows = np.linspace(0, image.shape[0] - 1, shape[0]).round().astype(int)
    cols = np.linspace(0, image.shape[1] - 1, shape[1]).round().astype(int)
    return image[np.ix_(rows, cols)]


def atlas_in_frame(affine, *, outlines: "pd.DataFrame | None" = None,
                   frame_shape: Tuple[int, int] = FRAME_SHAPE) -> "pd.DataFrame":
    """Atlas outlines mapped into frame pixels, with ``xi``/``yi`` columns added.

    Mirrors ``mesomap.mapper.AllenCortexMapper.transform_segmentation``: the CCF
    dorsal projection is resized to the frame shape and only then warped by the
    registration affine, so inverting the outline table takes the same two steps
    in the same order.
    """
    table = (load_outlines() if outlines is None else outlines).copy()
    x = ((table["ml_mm"] / ATLAS_RES_MM + ATLAS_SHAPE_ML / 2.0)
         * frame_shape[1] / ATLAS_SHAPE_ML)
    y = (table["ap_mm"] / ATLAS_RES_MM) * frame_shape[0] / ATLAS_SHAPE_AP
    warped = np.column_stack([x, y, np.ones(len(x))]) @ np.asarray(affine, float).T
    return table.assign(xi=warped[:, 0], yi=warped[:, 1])


def _stored_cortex(meta: Mapping, frame: np.ndarray | None) -> np.ndarray | None:
    """Cortex mask of *frame* at the threshold the dataset stores (mesomap ``cortex_mask``); None when the
    frame, the threshold or mesomap is missing."""
    threshold = meta.get("cortex_threshold")
    if frame is None or threshold is None:
        return None
    try:
        from mesomap.analysis import cortex_mask
    except ImportError:
        return None
    return cortex_mask(np.asarray(frame, float), float(threshold))


def load_parcellation(session, *, mask_dir=None, cortex_dir=None, frame_dir=None,
                      source: str = "mesomap",
                      frame_shape: Tuple[int, int] = FRAME_SHAPE) -> Parcellation:
    """Resolve the best parcellation available for *session*.

    Looks first for the mesomap label image written beside that recording's
    traces in *mask_dir* (``*_traces.mask.npy`` with its ``.regions.csv``),
    together with a cortex mask under ``*cortex_dir*/sub-<subject>_<session>/``
    and a reference frame in *frame_dir*.  Falls back to the label image the
    dataset carries in its own mesomap metadata (``mask_image`` with
    ``regions_table``, and ``frame_image`` unless *frame_dir* has a frame), and
    then to the registration affine stored there.

    Every directory is optional: pass the ones this machine has.
    """
    import pandas as pd

    meta = session._row.get((source, "meta"))
    stored_affine = meta.get("affine_matrix") if isinstance(meta, dict) else None
    stored_affine = None if stored_affine is None else np.asarray(stored_affine, float)
    if mask_dir is not None:
        pattern = f"*sub-{session.subject}_{session.session}_{session.task}_*"
        masks = sorted(Path(mask_dir).glob(pattern + "traces.mask.npy"))
        if masks:
            mask = np.load(masks[0])
            regions = pd.read_csv(str(masks[0]).replace(".mask.npy", ".regions.csv"))
            cortex = None
            if cortex_dir is not None:
                cortex = read_image(Path(cortex_dir) /
                                    f"sub-{session.subject}_{session.session}" /
                                    "cortical_mask.tif")
                cortex = resample_to(cortex, mask.shape)
            frame = None
            if frame_dir is not None:
                frame = read_image(Path(frame_dir) /
                                   f"sub-{session.subject}_{session.session}_"
                                   f"{session.task}_frame.png")
                frame = resample_to(frame, mask.shape)
            return Parcellation(kind="mask", mask=mask, regions=regions,
                                cortex=None if cortex is None else cortex > 0,
                                frame=frame, shape=tuple(mask.shape),
                                source=masks[0].name, affine=stored_affine)

    if isinstance(meta, dict) and meta.get("mask_image") is not None:
        mask = np.asarray(meta["mask_image"])
        frame = None
        if frame_dir is not None:
            frame = resample_to(read_image(Path(frame_dir) /
                                           f"sub-{session.subject}_{session.session}_"
                                           f"{session.task}_frame.png"), mask.shape)
        if frame is None and meta.get("frame_image") is not None:
            frame = resample_to(np.asarray(meta["frame_image"]), mask.shape)
        return Parcellation(kind="mask", mask=mask, regions=meta["regions_table"],
                            frame=frame, shape=tuple(mask.shape), cortex=_stored_cortex(meta, frame),
                            source=f"{source}.meta mask_image", affine=stored_affine)

    if isinstance(meta, dict) and "affine_matrix" in meta:
        frame = None
        if frame_dir is not None:
            frame = read_image(Path(frame_dir) /
                               f"sub-{session.subject}_{session.session}_"
                               f"{session.task}_frame.png")
            frame = resample_to(frame, frame_shape)
        return Parcellation(kind="affine",
                            outlines=atlas_in_frame(meta["affine_matrix"],
                                                    frame_shape=frame_shape),
                            inside=set(meta["regions_table"]["acronym"]),
                            frame=frame, shape=frame_shape,
                            source=f"{source}.meta affine")
    return Parcellation(kind="none", shape=frame_shape)


# ── Dorsal view of a frame-space label image ────────────────────────────

def orient_dorsal(image: np.ndarray, turns: int, mirror: bool) -> np.ndarray:
    """*image* rotated by *turns* quarter turns (:func:`numpy.rot90`), then mirrored left-right when *mirror*."""
    image = np.rot90(image, turns)
    return np.fliplr(image) if mirror else image


def dorsal_orientation(labels: np.ndarray, names: Mapping[int, str]) -> Tuple[int, bool]:
    """Quarter turns and mirror that show a frame-space label image as a dorsal view.

    Among the eight rotations and mirrors, picks the one that puts the motor
    areas (``MO*``) furthest above the visual areas (``VIS*``) and the left
    hemisphere (``L_*``) furthest left of the right one (``R_*``).  *names*
    maps label values to region names such as ``"L_MOp"``.  Apply the result
    with :func:`orient_dorsal`.
    """
    def centre(image: np.ndarray, prefix: str) -> np.ndarray:
        ids = [label for label, name in names.items() if name.startswith(prefix) or name[2:].startswith(prefix)]
        return np.argwhere(np.isin(image, ids)).mean(axis=0)

    def separation(turns: int, mirror: bool) -> float:
        image = orient_dorsal(labels, turns, mirror)
        return float(centre(image, "VIS")[0] - centre(image, "MO")[0] + centre(image, "R_")[1] - centre(image, "L_")[1])

    return max(((turns, mirror) for turns in range(4) for mirror in (False, True)), key=lambda pair: separation(*pair))


def label_outlines(labels: np.ndarray, *, shape: Tuple[int, int] | None = None) -> List[np.ndarray]:
    """Boundary polylines of every label > 0 in *labels*, as ``(n, 2)`` arrays of ``(x, y)`` image coordinates.

    With *shape*, coordinates are mapped onto a coarser grid of that shape made
    of block-averaged pixels: label pixel ``i`` lands at
    ``(i + 0.5) x shape / labels.shape - 0.5``.  Draw them with
    :class:`matplotlib.collections.LineCollection`.
    """
    from contourpy import contour_generator

    scale = np.ones(2) if shape is None else np.asarray(shape[::-1], float) / np.asarray(labels.shape[::-1], float)
    lines: List[np.ndarray] = []
    for label in np.unique(labels[labels > 0]):
        lines += contour_generator(z=(labels == label).astype(float)).lines(0.5)
    return [line * scale + (scale / 2 - 0.5) for line in lines]


def orient_points(xy: np.ndarray, shape: Tuple[int, int], turns: int, mirror: bool) -> np.ndarray:
    """``(x, y)`` image coordinates in an image of *shape* moved the way :func:`orient_dorsal` moves its pixels."""
    xy = np.asarray(xy, float).copy()
    height, width = shape
    for _ in range(turns % 4):                     # np.rot90: (x, y) -> (y, width - 1 - x)
        xy = np.column_stack([xy[:, 1], width - 1 - xy[:, 0]])
        height, width = width, height
    if mirror:
        xy[:, 0] = width - 1 - xy[:, 0]
    return xy


def fit_window_circle(points: np.ndarray) -> Tuple[float, float, float]:
    """Least-squares circle (x0, y0, r) through the convex hull of *points*, an (n, 2) array of x, y, or a 2-D
    boolean mask (x = column, y = row). The hull drops the midline notch and other inward bends, so the circle
    follows the outer edge of the imaged area: the cranial window drawn for reference."""
    from scipy.spatial import ConvexHull

    points = np.asarray(points)
    if points.dtype == bool:
        rows, cols = np.nonzero(points)
        points = np.column_stack([cols, rows])
    points = np.asarray(points, dtype=float)
    hull = points[ConvexHull(points).vertices]
    a = np.column_stack([2 * hull, np.ones(len(hull))])
    b = (hull ** 2).sum(axis=1)
    (x0, y0, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    return float(x0), float(y0), float(np.sqrt(c + x0 ** 2 + y0 ** 2))


@dataclass
class DorsalSegmentation:
    """A recording's cortical segmentation turned to a dorsal view: anterior up, left hemisphere left.

    ``labels`` and ``frame`` are the oriented label image and reference frame. ``names`` maps every label to a
    region name; ``filled`` holds the regions added from the atlas where the label image left a hole inside
    the cranial window (regions absent from the parcellation the traces came from). ``atlas`` holds the
    atlas polygons (``region``, ``k``, ``xi``, ``yi``) in oriented frame pixels and ``field`` the camera
    field's corners, both None without a registration affine. ``cortex`` is the oriented cortex mask, when
    the parcellation has one; :attr:`window` is the area the views show.
    """
    labels: np.ndarray
    names: Dict[int, str]
    frame: np.ndarray | None = None
    cortex: np.ndarray | None = None
    filled: set = None
    atlas: "pd.DataFrame | None" = None
    field: np.ndarray | None = None
    turns: int = 0
    mirror: bool = False

    @property
    def window(self) -> np.ndarray:
        """The cortex mask, or the labelled area when there is none."""
        return self.cortex if self.cortex is not None else self.labels > 0

    @property
    def window_circle(self) -> Tuple[float, float, float]:
        """:func:`fit_window_circle` of :attr:`window`, in oriented frame pixels."""
        return fit_window_circle(self.window)


def dorsal_segmentation(parcellation: Parcellation) -> DorsalSegmentation:
    """:class:`DorsalSegmentation` of a ``kind == "mask"`` *parcellation*.

    Unlabelled pixels enclosed by the labelled area are assigned the atlas region covering them (with
    :func:`atlas_in_frame` and the parcellation's affine); the orientation is :func:`dorsal_orientation`.
    """
    from matplotlib.path import Path as MplPath
    from scipy.ndimage import binary_fill_holes

    labels = np.asarray(parcellation.mask).copy()
    names = {int(label): name for label, name in zip(parcellation.regions.mask_label, parcellation.regions.acronym)}
    shape = labels.shape
    atlas, filled = None, set()
    if parcellation.affine is not None:
        atlas = atlas_in_frame(parcellation.affine, frame_shape=shape)
        holes = binary_fill_holes(labels > 0) & (labels == 0)
        rows, cols = np.nonzero(holes)
        centres = np.column_stack([cols, rows]).astype(float)
        next_label = max(names) + 1
        for name, polygon in atlas.groupby("region"):
            if name in names.values() or not centres.size:
                continue
            inside = MplPath(polygon.sort_values("k")[["xi", "yi"]].to_numpy()).contains_points(centres)
            if inside.any():
                labels[rows[inside], cols[inside]] = next_label
                names[next_label], next_label = name, next_label + 1
                filled.add(name)
                rows, cols, centres = rows[~inside], cols[~inside], centres[~inside]
    turns, mirror = dorsal_orientation(labels, names)
    corners = np.array([[-0.5, -0.5], [shape[1] - 0.5, -0.5], [shape[1] - 0.5, shape[0] - 0.5], [-0.5, shape[0] - 0.5]])
    if atlas is not None:
        atlas = atlas.assign(**dict(zip(("xi", "yi"), orient_points(atlas[["xi", "yi"]].to_numpy(), shape,
                                                                    turns, mirror).T)))
    return DorsalSegmentation(
        labels=orient_dorsal(labels, turns, mirror), names=names, filled=filled, atlas=atlas,
        cortex=None if parcellation.cortex is None else orient_dorsal(np.asarray(parcellation.cortex, bool), turns, mirror),
        frame=None if parcellation.frame is None else orient_dorsal(np.asarray(parcellation.frame, float), turns, mirror),
        field=None if atlas is None else orient_points(corners, shape, turns, mirror), turns=turns, mirror=mirror)

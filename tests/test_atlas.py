"""databench.atlas: the mesomap atlas without drawing, re-exported by databench.plotting.mesomap.

Run with pytest, or directly:
    python tests/test_atlas.py
"""
from __future__ import annotations

import subprocess
import sys

MOVED = ("REGION_GROUPS", "GROUP_ORDER", "ROI_GROUPS", "region_acronym", "region_group", "roi_group",
         "order_by_group", "group_blocks", "atlas_table_path", "load_outlines", "load_coords", "FRAME_SHAPE",
         "ATLAS_SHAPE_AP", "ATLAS_SHAPE_ML", "ATLAS_RES_MM", "Parcellation", "read_image", "resample_to",
         "atlas_in_frame", "load_parcellation", "orient_dorsal", "dorsal_orientation", "label_outlines",
         "orient_points", "DorsalSegmentation", "dorsal_segmentation")


def test_no_pyplot() -> None:
    code = "import sys, databench.atlas; sys.exit('matplotlib.pyplot' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0, "import databench.atlas loaded pyplot"


def test_old_names_are_the_same_objects() -> None:
    import databench.atlas as atlas
    import databench.plotting.mesomap as mesomap
    for name in MOVED:
        assert getattr(mesomap, name) is getattr(atlas, name), name


def test_groups() -> None:
    from databench.atlas import group_blocks, order_by_group, roi_group
    assert roi_group("L_VISp") == "Visual primary"
    regions = order_by_group(["R_VISp", "L_MOp", "L_VISp"])
    assert [group for group, _, _ in group_blocks(regions)] == list(dict.fromkeys(g for g, _, _ in group_blocks(regions)))


if __name__ == "__main__":
    for test in (test_no_pyplot, test_old_names_are_the_same_objects, test_groups):
        test()
        print(f"ok  {test.__name__}")


def test_fit_window_circle() -> None:
    import numpy as np

    from databench.atlas import fit_window_circle

    rows, cols = np.mgrid[:200, :240]
    disk = (cols - 130) ** 2 + (rows - 95) ** 2 <= 80 ** 2
    disk[:, 128:133] = False                                  # a midline notch: the hull bridges it
    x0, y0, r = fit_window_circle(disk)
    assert abs(x0 - 130) < 1 and abs(y0 - 95) < 1 and abs(r - 80) < 1.5
    angles = np.linspace(0, 2 * np.pi, 50, endpoint=False)
    points = np.column_stack([10 + 3 * np.cos(angles), -4 + 3 * np.sin(angles)])
    assert np.allclose(fit_window_circle(points), (10, -4, 3), atol=1e-6)


def test_band_coupling_phase() -> None:
    import numpy as np

    from databench.signal.spectral import band_coupling

    freqs = np.arange(0.25, 8.01, 0.25)
    power = np.ones((1, freqs.size))
    cross = np.exp(-1j * 0.5) * np.ones((1, freqs.size))      # row lags the reference by 0.5 rad
    out = band_coupling(freqs, power, np.ones(freqs.size), cross, (2.0, 4.0))
    assert np.isclose(out["phase_rad"][0], 0.5)
    assert np.isclose(out["lag_s"][0], 0.5 / (2 * np.pi * freqs[(freqs >= 2) & (freqs < 4)].mean()))

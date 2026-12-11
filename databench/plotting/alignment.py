"""Quick plot of an alignment run: ETA around locomotion onset and the measured lag per session.

The plot for looking at a result while you work, in databench's own simple
theme. A paper figure of the same tables is built with ``paperkit``.

    from databench.plotting.alignment import plot_alignment
    fig = plot_alignment(table, eta_group_means, truth_lag_s=0.25)
    run.save_figure(fig, "alignment.png")
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

__all__ = ["plot_alignment"]


def plot_alignment(
    table: pd.DataFrame,
    group_means: Optional[pd.DataFrame] = None,
    *,
    rois: Optional[Sequence[str]] = None,
    event: str = "onset",
    truth_lag_s: Optional[float] = None,
):
    """Two panels: ETA of each ROI around *event*, and lag per session on both clocks.

    *table* is :func:`databench.analysis.alignment.alignment_table`;
    *group_means* is ``EtaResult.group_means`` (omit it for the lag panel only).
    *truth_lag_s* draws the known lag (a synthetic session's truth) as a line.
    Returns the matplotlib Figure.
    """
    from databench.analysis.eta import plot_eta_traces
    from databench.plotting import get_theme, new_figure, style_axes

    get_theme()
    panels = 2 if group_means is not None else 1
    fig, axes = new_figure(1, panels, width=3.4 * panels, height_per_row=2.6, squeeze=False)
    axes = list(axes[0])

    if group_means is not None:
        ax = axes.pop(0)
        chosen = list(rois) if rois else sorted(group_means["ROI"].unique())
        plot_eta_traces(group_means, ax, event=event, rois=chosen)
        ax.set_xlabel(f"Time from locomotion {event} (s)")
        ax.set_ylabel("ΔF/F")
        ax.legend(frameon=False, fontsize="small")
        style_axes(ax)

    ax = axes.pop(0)
    x = np.arange(len(table))
    ax.plot(x, table["lag_s"] * 1e3, "o", label="hardware clock (NWB)")
    if table["lag_receipt_s"].notna().any():
        ax.plot(x, table["lag_receipt_s"] * 1e3, "s", mfc="none", label="receipt clock")
    if truth_lag_s is not None:
        ax.axhline(truth_lag_s * 1e3, ls="--", lw=0.8, color="0.4", label="truth")
    ax.set_xticks(x, [f"{s}" for s in table["Session"]])
    ax.set_xlim(-0.5, len(table) - 0.5)
    ax.set_ylabel(f"Lag of {table['signal'].iloc[0]} (ms)")
    ax.legend(frameon=False, fontsize="small")
    style_axes(ax)
    return fig

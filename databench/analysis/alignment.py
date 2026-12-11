"""Timing alignment: how far one signal lags another, and what a naive clock would report.

A check that the session timeline is right: a cortical signal that follows
running should lag running speed by the same amount in every session. The lag
is the peak of the cross-correlation of the two signals on a common time grid.
The same lag measured on a *naive* timeline (frames placed at the time the
computer received them, ``time + receipt latency``) shows the error that
hardware timing removes.

Which function do I want?

========================================  ===================================
You have                                  Use
========================================  ===================================
two ``(t, values)`` array pairs           :func:`signal_lag` (no databench
                                          objects; pure arrays)
a :class:`~databench.session.Session`     :func:`session_lag`
a :class:`~databench.session.SessionGroup` :func:`alignment_table`
========================================  ===================================

Example::

    from databench import Project
    from databench.analysis.alignment import alignment_table

    table = alignment_table(Project("<dataset>").sessions(), signal=("mesomap", "L_MOp"))
    table[["Session", "lag_s", "lag_receipt_s"]]
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # pragma: no cover
    from databench.session import Session

__all__ = ["Lag", "TABLE_COLUMNS", "alignment_table", "session_lag", "signal_lag"]

#: Columns of :func:`alignment_table`, in order.
TABLE_COLUMNS = (
    "Subject", "Session", "Task", "signal", "reference",
    "lag_s", "r", "lag_receipt_s", "receipt_latency_median_s",
)


@dataclass(frozen=True)
class Lag:
    """``lag_s``: how long *y* trails *x* (positive: *y* later). ``r``: correlation at that lag."""

    lag_s: float
    r: float


def signal_lag(
    t_x: np.ndarray,
    x: np.ndarray,
    t_y: np.ndarray,
    y: np.ndarray,
    *,
    max_lag_s: float = 1.0,
    dt: float = 0.005,
) -> Lag:
    """Lag of *y* behind *x* at the peak of their cross-correlation.

    Both signals are linearly interpolated onto one grid of step *dt* over the
    time they share and correlated at every lag within
    ``±max_lag_s`` (Pearson r over the overlap). A parabola through the peak and its two neighbors gives a
    lag finer than *dt*. Non-finite samples are dropped first.
    """
    t_x, x = _finite(t_x, x)
    t_y, y = _finite(t_y, y)
    start, stop = max(t_x[0], t_y[0]), min(t_x[-1], t_y[-1])
    max_k = int(round(max_lag_s / dt))
    grid = np.arange(start, stop, dt)
    if grid.size < 2 * max_k + 3:
        raise ValueError(
            f"signals share {stop - start:.2f} s; a lag search of ±{max_lag_s} s needs more overlap"
        )
    xi = np.interp(grid, t_x, x)
    yi = np.interp(grid, t_y, y)
    n = grid.size
    lags = np.arange(-max_k, max_k + 1)
    r = np.array([
        _pearson(xi[: n - k], yi[k:]) if k >= 0 else _pearson(xi[-k:], yi[: n + k])
        for k in lags
    ])
    i = int(np.argmax(r))
    shift = 0.0
    if 0 < i < r.size - 1:
        left, mid, right = r[i - 1], r[i], r[i + 1]
        denom = left - 2 * mid + right
        if denom != 0:
            shift = 0.5 * (left - right) / denom
    return Lag(lag_s=float((lags[i] + shift) * dt), r=float(r[i]))


def session_lag(
    session: "Session",
    *,
    signal: tuple[str, str] = ("mesomap", "L_MOp"),
    reference: tuple[str, str] = ("treadmill", "speed_mm"),
    receipt_latency: Optional[tuple[str, str]] = ("meso_receipt_latency", "data"),
    max_lag_s: float = 1.0,
    dt: float = 0.005,
) -> dict:
    """One row of :func:`alignment_table` for *session*.

    *signal* and *reference* are ``(source, feature)`` pairs; each source's
    ``time_elapsed_s`` is its time axis. *receipt_latency* names a series of
    per-frame receipt latencies (seconds) on the signal's camera; the signal
    is re-timed at ``time + latency`` to give ``lag_receipt_s``, the lag a
    receipt-time clock would report. Pass ``None`` to skip it.
    """
    t_sig = np.asarray(session.time(signal[0]), dtype=float)
    y = np.asarray(session.signal(*signal), dtype=float)
    t_ref = np.asarray(session.time(reference[0]), dtype=float)
    x = np.asarray(session.signal(*reference), dtype=float)
    lag = signal_lag(t_ref, x, t_sig, y, max_lag_s=max_lag_s, dt=dt)
    row = {
        "Subject": session.subject, "Session": session.session, "Task": session.task,
        "signal": "/".join(signal), "reference": "/".join(reference),
        "lag_s": lag.lag_s, "r": lag.r, "lag_receipt_s": np.nan, "receipt_latency_median_s": np.nan,
    }
    if receipt_latency is not None:
        t_lat = np.asarray(session.time(receipt_latency[0]), dtype=float)
        latency = np.asarray(session.signal(*receipt_latency), dtype=float)
        t_lat, latency = _finite(t_lat, latency)
        received = t_sig + np.interp(t_sig, t_lat, latency)
        row["lag_receipt_s"] = signal_lag(t_ref, x, received, y, max_lag_s=max_lag_s, dt=dt).lag_s
        row["receipt_latency_median_s"] = float(np.median(latency))
    return row


def alignment_table(sessions: "Iterable[Session]", **kwargs) -> pd.DataFrame:
    """:func:`session_lag` for every session, one row each (columns :data:`TABLE_COLUMNS`)."""
    rows = [session_lag(session, **kwargs) for session in sessions]
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def _finite(t: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=float).ravel()
    values = np.asarray(values, dtype=float).ravel()
    n = min(t.size, values.size)
    t, values = t[:n], values[:n]
    keep = np.isfinite(t) & np.isfinite(values)
    order = np.argsort(t[keep], kind="stable")
    t, values = t[keep][order], values[keep][order]
    if t.size < 2:
        raise ValueError("a signal needs at least two finite samples")
    return t, values


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    scale = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / scale) if scale > 0 else 0.0

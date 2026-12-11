"""Alignment check: how far a cortical signal lags running speed, per session.

    python -m databench.examples.alignment <dataset> [--truth-lag 0.25] [--outputs outputs]

<dataset> is a `datakit build` folder, an .npz archive, an .nwb file or a
folder of them. Writes into outputs/<alias>/alignment/<YYMMDD>/:

    alignment.csv        one row per session (databench.analysis.alignment.TABLE_COLUMNS)
    eta_group_means.csv  ETA of each mesomap region around locomotion onset
    alignment.png        quick plot (databench theme; the paper figure is paperkit's job)
    provenance.json, report.md

On a synthetic session (`mesofield synth`) the truth lag is 0.25 s.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from databench import Project
from databench.analysis.alignment import alignment_table
from databench.analysis.eta import EtaAnalysis
from databench.analysis.locomotion import locomotion_events
from databench.plotting.alignment import plot_alignment

SIGNAL = ("mesomap", "L_MOp")          # the cortical signal
REFERENCE = ("treadmill", "speed_mm")  # what it should follow
ROIS = ("L_MOp", "L_VISp")             # mesomap regions for the ETA
WINDOW_S = (-2.0, 4.0)
BASELINE_S = (-2.0, -1.0)
DT_S = 0.025


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("--truth-lag", type=float, default=None, help="known lag in seconds, drawn as a line")
    parser.add_argument("--outputs", default="outputs", help="output root (default: outputs)")
    args = parser.parse_args(argv)

    project = Project(args.dataset, output_root=args.outputs)
    sessions = project.sessions()
    table = alignment_table(sessions, signal=SIGNAL, reference=REFERENCE)
    events = locomotion_events(sessions, event_types=("onset",))
    eta = EtaAnalysis(roi_columns=ROIS, window=WINDOW_S, baseline=BASELINE_S, dt=DT_S).run(sessions, events)

    run = project.run(name="alignment")
    run.save_table(table, "alignment.csv")
    run.save_table(eta.group_means, "eta_group_means.csv")
    run.save_figure(plot_alignment(table, eta.group_means, rois=ROIS, truth_lag_s=args.truth_lag), "alignment.png")
    out = run.finish(notes=f"lag of {'/'.join(SIGNAL)} behind {'/'.join(REFERENCE)}; truth {args.truth_lag}")
    print(table[["Session", "lag_s", "lag_receipt_s", "receipt_latency_median_s"]].to_string(index=False))
    print(f"Next: paperkit figure from {out}")
    return out


if __name__ == "__main__":
    main()

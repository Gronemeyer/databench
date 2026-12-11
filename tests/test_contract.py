"""databench reads the suite contract: dataset folders, NWB files, and the alignment analysis."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from databench import Project
from databench.analysis.alignment import TABLE_COLUMNS, alignment_table, signal_lag
from mesokit_schema import IncompatibleVersionError
from mesokit_schema.testing import write_example_dataset, write_nwb_like


def test_signal_lag_recovers_a_known_shift():
    t = np.arange(0, 60, 0.02)
    rng = np.random.default_rng(0)
    x = np.convolve(rng.normal(size=t.size), np.ones(25) / 25, mode="same")
    t_y = np.arange(0, 60, 0.025)
    y = np.interp(t_y - 0.25, t, x)            # y follows x 250 ms later
    lag = signal_lag(t, x, t_y, y, max_lag_s=1.0)
    assert lag.lag_s == pytest.approx(0.25, abs=0.003)
    assert lag.r > 0.99


def test_signal_lag_needs_overlap():
    t = np.linspace(0, 1, 50)
    with pytest.raises(ValueError, match="more overlap"):
        signal_lag(t, t, t, t, max_lag_s=1.0)


def test_project_opens_a_dataset_folder(tmp_path):
    folder = write_example_dataset(tmp_path / "dataset", sessions=2)
    project = Project(folder, output_root=tmp_path / "outputs")
    assert project.dataset_path == folder / "dataset.npz"
    assert project.all_sessions == ["ses-01", "ses-02"]
    session = project.first_session()
    assert session.signal("mesomap", "L_VISp").shape == (200,)


def test_project_opens_a_bare_folder_name(tmp_path, monkeypatch):
    write_example_dataset(tmp_path / "dataset")
    monkeypatch.chdir(tmp_path)
    assert Project("dataset").dataset_path.name == "dataset.npz"


def test_project_opens_nwb_files(tmp_path):
    nwb = write_nwb_like(tmp_path / "exp" / "ses-01")
    assert len(Project(nwb).df) == 1
    write_nwb_like(tmp_path / "exp" / "ses-02", session="02", seed=1)
    assert len(Project(tmp_path / "exp").df) == 2


def test_project_refuses_another_major(tmp_path):
    folder = write_example_dataset(tmp_path / "dataset")
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["schema_version"] = "2.0.0"
    (folder / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(IncompatibleVersionError, match="datakit build"):
        Project(folder)


def test_h5_reads_the_dataset_key(tmp_path):
    pytest.importorskip("tables")
    frame = pd.DataFrame({("a", "x"): [1.0]}, index=pd.MultiIndex.from_tuples(
        [("S", "ses-01", "task-t")], names=["Subject", "Session", "Task"]))
    path = tmp_path / "d.h5"
    frame.to_hdf(path, key="dataset")
    assert len(Project(path).df) == 1


def test_alignment_table_on_a_session(tmp_path):
    t = np.arange(0, 30, 0.025)
    speed = np.where((t % 10) > 5, 150.0, 0.0)
    dff = np.interp(t - 0.25, t, speed) / 3000
    index = pd.MultiIndex.from_tuples([("S", "ses-01", "task-t")], names=["Subject", "Session", "Task"])
    columns = pd.MultiIndex.from_tuples([
        ("mesomap", "L_MOp"), ("mesomap", "time_elapsed_s"),
        ("treadmill", "speed_mm"), ("treadmill", "time_elapsed_s"),
        ("meso_receipt_latency", "data"), ("meso_receipt_latency", "time_elapsed_s"),
    ], names=["Source", "Feature"])
    frame = pd.DataFrame([[dff, t, speed, t, np.full(t.size, 0.02), t]], index=index, columns=columns)
    frame.to_pickle(tmp_path / "d.pkl")
    table = alignment_table(Project(tmp_path / "d.pkl").sessions())
    assert list(table.columns) == list(TABLE_COLUMNS)
    row = table.iloc[0]
    assert row["lag_s"] == pytest.approx(0.25, abs=0.005)
    assert row["lag_receipt_s"] - row["lag_s"] == pytest.approx(0.02, abs=0.005)
    assert row["receipt_latency_median_s"] == pytest.approx(0.02)

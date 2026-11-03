"""Project.latest_run_dir: untagged runs by default, and the newer_than staleness check.

Run with pytest, or directly:
    python tests/test_latest_run_dir.py
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from databench.project import Project


def project(output_root: Path) -> Project:
    """A Project with only the attributes latest_run_dir reads (no dataset needed)."""
    proj = object.__new__(Project)
    proj.output_root = output_root
    proj.alias = "demo"
    return proj


def finished_run(root: Path, name: str, mtime: float) -> Path:
    run = root / "demo" / "measures" / name
    run.mkdir(parents=True)
    provenance = run / "provenance.json"
    provenance.write_text(json.dumps({"code": {"script": "analysis/measures.qmd"}}))
    os.utime(provenance, (mtime, mtime))
    return run


def test_untagged_by_default(tmp_path: Path) -> None:
    finished_run(tmp_path, "261020", 1000)
    finished_run(tmp_path, "261020_trial", 2000)
    proj = project(tmp_path)
    assert proj.latest_run_dir("measures").name == "261020"
    assert proj.latest_run_dir("measures", tag="trial").name == "261020_trial"


def test_newer_than(tmp_path: Path) -> None:
    finished_run(tmp_path, "261020", 1000)
    source = tmp_path / "definitions.py"
    source.write_text("BAND = (3, 4.5)\n")
    os.utime(source, (500, 500))
    proj = project(tmp_path)
    assert proj.latest_run_dir("measures", newer_than=[source]).name == "261020"
    os.utime(source, (1500, 1500))
    try:
        proj.latest_run_dir("measures", newer_than=[source])
    except RuntimeError as error:
        assert "definitions.py" in str(error) and "analysis/measures.qmd" in str(error)
    else:
        raise AssertionError("a run older than its definitions was returned")


def test_unfinished_run(tmp_path: Path) -> None:
    (tmp_path / "demo" / "measures" / "261020").mkdir(parents=True)
    source = tmp_path / "definitions.py"
    source.write_text("")
    proj = project(tmp_path)
    assert proj.latest_run_dir("measures").name == "261020"
    try:
        proj.latest_run_dir("measures", newer_than=[source])
    except RuntimeError as error:
        assert "did not finish" in str(error)
    else:
        raise AssertionError("an unfinished run was returned")


if __name__ == "__main__":
    for test in (test_untagged_by_default, test_newer_than, test_unfinished_run):
        with tempfile.TemporaryDirectory() as folder:
            test(Path(folder))
        print(f"ok  {test.__name__}")

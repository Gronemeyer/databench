"""Finding datasets.toml: DATABENCH_DATASETS first, then the nearest file at or above cwd."""
from __future__ import annotations

from pathlib import Path

import pytest

from databench.config import _find_datasets_toml, dataset_params


def write(path: Path, alias: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'default = "{alias}"\n[datasets.{alias}]\npath = "data/{alias}.npz"\n')
    return path


def test_walks_up_from_cwd(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABENCH_DATASETS", raising=False)
    found = write(tmp_path / "datasets.toml", "walked")
    (tmp_path / "analysis").mkdir()
    monkeypatch.chdir(tmp_path / "analysis")
    assert _find_datasets_toml() == found


def test_environment_variable_names_the_file(tmp_path, monkeypatch):
    write(tmp_path / "datasets.toml", "walked")
    write(tmp_path / "config" / "dataset.toml", "named")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABENCH_DATASETS", "config/dataset.toml")
    assert _find_datasets_toml() == Path("config/dataset.toml")
    assert dataset_params()["path"] == Path("data/named.npz")


def test_environment_variable_must_name_a_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABENCH_DATASETS", "config/missing.toml")
    with pytest.raises(FileNotFoundError, match="DATABENCH_DATASETS"):
        _find_datasets_toml()

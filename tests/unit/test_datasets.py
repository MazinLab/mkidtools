"""Unit tests for mkidtools.datasets (locating the optional tutorial datasets)."""

import pytest

from mkidtools.datasets import TUTORIAL_DATA_ENV, tutorial_data_dir

pytestmark = pytest.mark.unit


def test_env_var_name():
    assert TUTORIAL_DATA_ENV == "MKIDTOOLS_TUTORIAL_DATA"


def test_unset_returns_none(monkeypatch):
    monkeypatch.delenv(TUTORIAL_DATA_ENV, raising=False)
    assert tutorial_data_dir() is None
    assert tutorial_data_dir("temperature_sweep") is None


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_returns_none(monkeypatch, value):
    monkeypatch.setenv(TUTORIAL_DATA_ENV, value)
    assert tutorial_data_dir() is None
    assert tutorial_data_dir("temperature_sweep") is None


def test_missing_root_returns_none(monkeypatch, tmp_path):
    monkeypatch.setenv(TUTORIAL_DATA_ENV, str(tmp_path / "does_not_exist"))
    assert tutorial_data_dir() is None
    assert tutorial_data_dir("temperature_sweep") is None


def test_root_that_is_a_file_returns_none(monkeypatch, tmp_path):
    f = tmp_path / "not_a_dir"
    f.write_text("x")
    monkeypatch.setenv(TUTORIAL_DATA_ENV, str(f))
    assert tutorial_data_dir() is None


def test_root_and_subfolder(monkeypatch, tmp_path):
    (tmp_path / "temperature_sweep").mkdir()
    monkeypatch.setenv(TUTORIAL_DATA_ENV, str(tmp_path))
    assert tutorial_data_dir() == tmp_path.resolve()
    got = tutorial_data_dir("temperature_sweep")
    assert got == (tmp_path / "temperature_sweep").resolve()
    assert got.is_absolute()
    # a dataset that is not there
    assert tutorial_data_dir("analog_run") is None


def test_result_is_resolved(monkeypatch, tmp_path):
    """Relative paths and symlinks are resolved."""
    real = tmp_path / "real"
    (real / "analog_run").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    monkeypatch.setenv(TUTORIAL_DATA_ENV, str(link))
    assert tutorial_data_dir("analog_run") == (real / "analog_run").resolve()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(TUTORIAL_DATA_ENV, "real")
    assert tutorial_data_dir() == real.resolve()

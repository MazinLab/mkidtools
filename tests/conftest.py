"""Shared pytest configuration and fixtures."""

from pathlib import Path

import pytest
import yaml

from mkidtools.datasets import tutorial_data_dir

# Repository root (tests/ is one level below it).
_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def temperature_sweep_dir():
    """Return the ``temperature_sweep`` tutorial dataset folder, or skip the test.

    The tutorial datasets live outside git (see :mod:`mkidtools.datasets`); point
    ``MKIDTOOLS_TUTORIAL_DATA`` at them to run the ``realdata`` tests.
    """
    path = tutorial_data_dir("temperature_sweep")
    if path is None:
        pytest.skip(
            "tutorial dataset 'temperature_sweep' not available (set MKIDTOOLS_TUTORIAL_DATA)"
        )
    return path


# Keys that every ``temperature_sweep/metadata.yaml`` must provide.
_TEMPERATURE_SWEEP_METADATA_KEYS = ("T_c_K", "input_attenuation_dB")


@pytest.fixture(scope="session")
def temperature_sweep_metadata(temperature_sweep_dir):
    """Return the ``temperature_sweep`` dataset's ``metadata.yaml`` as a dict, or skip the test.

    The measured film properties needed to analyse the dataset live next to the data, not
    in git. Required keys (both floats):

    - ``T_c_K``: film T_c [K] from DC transport;
    - ``input_attenuation_dB``: total VNA-output to device-input attenuation [dB].

    Skips if the file is missing, is not a YAML mapping, or lacks a required key.
    """
    meta_path = temperature_sweep_dir / "metadata.yaml"
    if not meta_path.is_file():
        pytest.skip(f"tutorial dataset 'temperature_sweep' has no metadata.yaml ({meta_path})")
    meta = yaml.safe_load(meta_path.read_text())
    if not isinstance(meta, dict):
        pytest.skip(f"{meta_path} is not a YAML mapping")
    missing = [k for k in _TEMPERATURE_SWEEP_METADATA_KEYS if meta.get(k) is None]
    if missing:
        pytest.skip(f"{meta_path} lacks required key(s): {', '.join(missing)}")
    for k in _TEMPERATURE_SWEEP_METADATA_KEYS:
        meta[k] = float(meta[k])
    return meta


@pytest.fixture
def diagnostic_plot_dir():
    """Return ``<repo>/diagnostic_plots/``, creating it if needed.

    Shared by all diagnostic tests so their figures land in one place
    (``diagnostic_plots/`` at the repo root, gitignored) regardless of the
    directory pytest is invoked from.
    """
    plot_dir = _REPO_ROOT / "diagnostic_plots"
    plot_dir.mkdir(exist_ok=True)
    return plot_dir


@pytest.fixture
def plot_dir(diagnostic_plot_dir):
    """Alias for :func:`diagnostic_plot_dir` (name used by test_mb_diagnostic.py)."""
    return diagnostic_plot_dir


def pytest_addoption(parser):
    parser.addoption(
        "--diagnostic",
        action="store_true",
        default=False,
        help="Run diagnostic tests that generate plots for human review.",
    )


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--diagnostic"):
        skip_diagnostic = pytest.mark.skip(reason="pass --diagnostic to run")
        for item in items:
            if "diagnostic" in item.keywords:
                item.add_marker(skip_diagnostic)

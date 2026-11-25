"""Locate the optional tutorial datasets of measured MKID data.

The tutorials and the ``realdata`` tests run on :mod:`mkidtools.simulate` data by default.
Measured data are too large to keep in git, so they live outside the repository, in a folder
the lab shares. To use them, copy (or mount) that folder anywhere and point the environment
variable ``MKIDTOOLS_TUTORIAL_DATA`` at it::

    export MKIDTOOLS_TUTORIAL_DATA=/path/to/mkidtools-tutorial-data

The folder holds one subfolder per dataset:

``temperature_sweep/``
    A VNA temperature and power sweep of three resonators, as one NPZ file per resonator and
    bath temperature in the layout that :func:`mkidtools.io.load_temperature_sweep` and
    :func:`mkidtools.io.load_temperature_power_directory` read (see :mod:`mkidtools.io` for
    the NPZ and CSV formats).
``analog_run/``
    A trimmed analog-readout photon-pulse run (sweep, noise and pulse files in the
    mkidcalculator file format that :mod:`mkidtools.io.analog_readout` reads).

Code that uses the data calls :func:`tutorial_data_dir` and falls back to simulated data, or
skips, when it returns ``None``.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["TUTORIAL_DATA_ENV", "tutorial_data_dir"]

#: Name of the environment variable that points at the tutorial-data folder.
TUTORIAL_DATA_ENV = "MKIDTOOLS_TUTORIAL_DATA"


def tutorial_data_dir(name: str | None = None) -> Path | None:
    """Return the tutorial-data folder, or one dataset inside it, if it is available.

    Parameters
    ----------
    name : str, optional
        Dataset subfolder, e.g. ``"temperature_sweep"`` or ``"analog_run"``. If omitted, the
        top-level tutorial-data folder is returned.

    Returns
    -------
    pathlib.Path or None
        The resolved (absolute) path of the folder. ``None`` if ``MKIDTOOLS_TUTORIAL_DATA`` is
        unset or empty, or if the folder (or its ``name`` subfolder) does not exist.

    Examples
    --------
    >>> from mkidtools.datasets import tutorial_data_dir
    >>> path = tutorial_data_dir("temperature_sweep")
    >>> path is None or path.is_dir()  # None when the data are not available
    True
    """
    root = os.environ.get(TUTORIAL_DATA_ENV, "").strip()
    if not root:
        return None
    path = Path(root).expanduser()
    if name is not None:
        path = path / name
    if not path.is_dir():
        return None
    return path.resolve()

"""Run the computer-algebra verification scripts for the IQ-inversion derivations.

Each ``docs/derivations/iq_inversion_d*.py`` asserts its identities (sympy) and
high-precision numerical checks (mpmath) inside ``run_all()``.  This test imports each by
path (the directory is not a package) and runs it.  See ``docs/background/iq-inversion.md``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sympy")
pytest.importorskip("mpmath")

_DERIV_DIR = Path(__file__).resolve().parents[2] / "docs" / "derivations"
_SCRIPTS = sorted(_DERIV_DIR.glob("iq_inversion_d*.py"))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"iq_inversion_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_derivation_scripts_present():
    assert [p.stem for p in _SCRIPTS] == ["iq_inversion_d1"]


@pytest.mark.unit
@pytest.mark.parametrize("path", _SCRIPTS, ids=[p.stem for p in _SCRIPTS])
def test_derivation_script(path):
    module = _load(path)
    results = module.run_all()
    assert isinstance(results, dict) and results

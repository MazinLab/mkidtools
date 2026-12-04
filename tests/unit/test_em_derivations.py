"""Run the computer-algebra verification scripts for the electromagnetic solver.

Each ``docs/derivations/em_d*.py`` asserts its identities inside ``run_all()``: the coupling quality
factor from the shunt and series coupling of a matched feedline (d1), the magnetic energy of the
charging current of a sheet on a dielectric half-space, gamma = (1 + eps_r^2)/(1 + eps_r)^2 (d2),
and the finite-volume face conductance with alpha from Hellmann-Feynman (d3). This test imports each
script by path (the directory is not a package) and runs it. See ``docs/background/em-solver.md``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sympy")
pytest.importorskip("mpmath")

_DERIV_DIR = Path(__file__).resolve().parents[2] / "docs" / "derivations"
_SCRIPTS = sorted(_DERIV_DIR.glob("em_d*.py"))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"em_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_derivation_scripts_present():
    assert [p.stem.split("_")[1] for p in _SCRIPTS] == ["d1", "d2", "d3"]


@pytest.mark.unit
@pytest.mark.parametrize("path", _SCRIPTS, ids=[p.stem for p in _SCRIPTS])
def test_derivation_script(path):
    results = _load(path).run_all()
    assert isinstance(results, dict) and results

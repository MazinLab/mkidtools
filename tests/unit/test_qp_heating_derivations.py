"""Run the computer-algebra verification scripts for the quasiparticle-heating derivations.

Each script in ``docs/derivations/qp_heating_d*.py`` asserts its identities (sympy) or
high-precision numerical checks inside ``run_all()``; this test imports each by path (the
directory is not a package) and runs it.  See ``docs/background/readout-heating.md``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sympy")
pytest.importorskip("mpmath")

_DERIV_DIR = Path(__file__).resolve().parents[2] / "docs" / "derivations"
_SCRIPTS = sorted(_DERIV_DIR.glob("qp_heating_d*.py"))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"qp_heating_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_all_eight_derivations_present():
    stems = {p.stem.split("_")[2] for p in _SCRIPTS}
    assert {f"d{i}" for i in range(1, 9)} <= stems


@pytest.mark.unit
@pytest.mark.parametrize("path", _SCRIPTS, ids=[p.stem for p in _SCRIPTS])
def test_derivation_script(path):
    module = _load(path)
    results = module.run_all()
    assert isinstance(results, dict) and results

"""Run the computer-algebra verification scripts for the multilayer Usadel solver.

Each ``docs/derivations/usadel_multilayer_d*.py`` asserts its identities (sympy) and
high-precision numerical checks (mpmath) inside ``run_all()``: the Kupriyanov-Lukichev
conditions and flux symmetry (d1), the gap-equation forms and Matsubara machinery (d2), the
supercurrent prefactor, London limit and depairing energy (d3), the McMillan reduction and
minigap constant (d4), the retarded symmetry and fold (d5), the mapping of the quasistatic
L_k(J) onto the resonator shift, n_KI and the Swenson a (d6), and the finite-frequency sigma_2
(Kramers-Kronig, BCS c_2 = 1/16) with the thin-film slab expansions (d7).  This test imports each by
path (the directory is not a package) and runs it.  See ``docs/background/proximity-effect.md``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sympy")
pytest.importorskip("mpmath")

_DERIV_DIR = Path(__file__).resolve().parents[2] / "docs" / "derivations"
_SCRIPTS = sorted(_DERIV_DIR.glob("usadel_multilayer_d*.py"))


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(f"usadel_multilayer_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_derivation_scripts_present():
    assert [p.stem.split("_")[2] for p in _SCRIPTS] == ["d1", "d2", "d3", "d4", "d5", "d6", "d7"]


@pytest.mark.unit
@pytest.mark.parametrize("path", _SCRIPTS, ids=[p.stem for p in _SCRIPTS])
def test_derivation_script(path):
    module = _load(path)
    results = module.run_all()
    assert isinstance(results, dict) and results

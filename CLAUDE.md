# mkidtools — notes for Claude Code

Python package for MKID data analysis: S21 resonator fits (VNA and analog IQ-mixer readout), temperature and power
sweeps (Mattis–Bardeen, TLS, readout heating), analog-readout photon-pulse processing, resonator identification, and
superconductivity models (BCS gap, Mattis–Bardeen, multilayer Usadel). Import name `mkidtools`, src layout
(`src/mkidtools/`), Python ≥3.10, GPL-3.0-only.

Read `CONTRIBUTING.md` for the conventions; the essentials:

- Physics models in `models/` are pure functions with no lmfit; fitting machinery lives in `fitting/`.
- NumPy docstrings with units on every public function, and `References` for physics formulas. Cite sources: much of
  `pulses/`, `models/s21.py` and `io/analog_readout.py` follows N. Zobrist's mkidcalculator (GPL-3.0); keep those
  credits and permalinks.
- Tests: `pytest` (unit + integration). `pytest --nbmake docs/tutorials/` for the notebooks, `mkdocs build --strict`
  for the docs, `ruff check .` for lint.
- Don't add dataset-specific scripts, data or results to this repo; they belong in a separate analysis repository.
- Tutorial notebooks in `docs/tutorials/` run on `mkidtools.simulate` data. Re-execute them with
  `python tools/execute_notebooks.py`, which unsets `MKIDTOOLS_TUTORIAL_DATA` so no real-data output gets committed.
- Parallel code must use top-level, importable worker functions with a `spawn` context (see
  `docs/how-to/parallel.md`), so it works from Jupyter on macOS and Windows.

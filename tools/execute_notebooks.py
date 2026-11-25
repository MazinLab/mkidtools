"""Re-execute the tutorial notebooks in place, so their committed outputs match the code.

Run this after changing a tutorial or anything it calls:

    python tools/execute_notebooks.py                 # all notebooks in docs/tutorials/
    python tools/execute_notebooks.py docs/tutorials/01_s21_resonator_fit.ipynb

``MKIDTOOLS_TUTORIAL_DATA`` is removed from the environment first, so the optional real-data
sections skip and only synthetic-data results end up in the committed notebooks. Real data and
results derived from it must never be committed. Every cell that calls ``tutorial_data_dir(``
must print the skip message ("Tutorial data not found ...") when the data are absent, and keep
all real-data work inside ``if data_dir is not None:`` blocks; the script refuses to write a
notebook in which such a cell did not print that message.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

REPO = Path(__file__).resolve().parents[1]
TUTORIALS = REPO / "docs" / "tutorials"
SKIP_MARKER = "Tutorial data not found"


def execute(path: Path, timeout: int) -> None:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    start = time.time()
    client.execute()
    for cell in nb.cells:
        cell.metadata.pop("execution", None)
    for cell in nb.cells:
        if cell.cell_type != "code" or "tutorial_data_dir(" not in cell.source:
            continue
        printed = "".join(o.get("text", "") for o in cell.get("outputs", []))
        if SKIP_MARKER not in printed:
            raise RuntimeError(
                f"{path.name}: a real-data cell did not print '{SKIP_MARKER}'; is "
                "MKIDTOOLS_TUTORIAL_DATA set in the kernel's environment? Not writing outputs."
            )
    nbformat.write(nb, path)
    print(f"{path.relative_to(REPO)}: executed in {time.time() - start:.0f} s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "notebooks", nargs="*", type=Path, help="default: all of docs/tutorials/*.ipynb"
    )
    ap.add_argument("--timeout", type=int, default=1800, help="per-cell timeout [s]")
    args = ap.parse_args()
    os.environ.pop("MKIDTOOLS_TUTORIAL_DATA", None)
    paths = args.notebooks or sorted(TUTORIALS.glob("*.ipynb"))
    for path in paths:
        execute(path.resolve(), args.timeout)
    return 0


if __name__ == "__main__":
    sys.exit(main())

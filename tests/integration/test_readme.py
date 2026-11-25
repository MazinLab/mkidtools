"""The README quickstart must run exactly as written."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[2] / "README.md"


def _quickstart_code() -> str:
    text = README.read_text()
    section = text.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"```python\n(.*?)```", section, flags=re.DOTALL)
    assert blocks, "no python code block under '## Quickstart' in README.md"
    return "\n".join(blocks)


@pytest.mark.integration
def test_readme_quickstart_runs():
    code = _quickstart_code()
    exec(compile(code, "README.md quickstart", "exec"), {"__name__": "__readme__"})

"""Griffe extension: render the reStructuredText markup used in mkidtools docstrings as Markdown.

The docstrings are written for Sphinx-style readers (``:func:`name```, ``:math:`x```,
``.. math::`` blocks). mkdocstrings renders docstrings as Markdown, so this extension rewrites
that markup when the API reference is built. The source docstrings are not modified.

- ``:func:`~pkg.mod.f``` becomes ``f()`` (code); without ``~`` the full dotted name is kept.
- ``:class:``, ``:mod:``, ``:meth:``, ``:data:``, ``:attr:``, ``:obj:``, ``:exc:`` likewise.
- ``:math:`x``` becomes ``$x$``; a ``.. math::`` block becomes a ``$$ ... $$`` display block.
"""

from __future__ import annotations

import re
import textwrap

import griffe

_ROLE = re.compile(r":(func|meth|class|mod|data|attr|obj|exc|const|py:\w+):`([^`]+)`")
_MATH_INLINE = re.compile(r":math:`([^`]+)`")
_MATH_BLOCK = re.compile(r"^(?P<indent>[ \t]*)\.\. math::[ \t]*(?P<first>.*)\n", re.MULTILINE)


def _role(match: re.Match[str]) -> str:
    kind, target = match.group(1), match.group(2).strip()
    # explicit title form: "title <target>"
    titled = re.match(r"(.+?)\s*<(.+)>$", target)
    if titled:
        return f"`{titled.group(1)}`"
    short = target.startswith("~")
    target = target.lstrip("~")
    if short:
        target = target.split(".")[-1]
    if kind in ("func", "meth") and not target.endswith(")"):
        target += "()"
    return f"`{target}`"


def _math_blocks(text: str) -> str:
    out, pos = [], 0
    for m in _MATH_BLOCK.finditer(text):
        indent = m.group("indent")
        start = m.end()
        lines = [m.group("first")] if m.group("first").strip() else []
        # body: following lines that are blank or indented deeper than the directive
        rest = text[start:].split("\n")
        body = []
        for line in rest:
            if line.strip() == "" or (len(line) - len(line.lstrip())) > len(indent):
                body.append(line)
            else:
                break
        while body and body[-1].strip() == "":
            body.pop()
        consumed = sum(len(b) + 1 for b in body)
        math = "\n".join(lines + [textwrap.dedent("\n".join(body)).strip()]).strip()
        out.append(text[pos : m.start()])
        body_text = "\n".join(indent + line for line in math.split("\n"))
        out.append(f"{indent}$$\n{body_text}\n{indent}$$\n")
        pos = start + consumed
    out.append(text[pos:])
    return "".join(out)


def rewrite(text: str) -> str:
    text = _math_blocks(text)
    text = _MATH_INLINE.sub(lambda m: f"${m.group(1)}$", text)
    return _ROLE.sub(_role, text)


class SphinxRoles(griffe.Extension):
    """Rewrite Sphinx roles and math directives in every docstring."""

    def on_object(self, *, obj: griffe.Object, **kwargs) -> None:  # noqa: D102
        if obj.docstring is not None:
            obj.docstring.value = rewrite(obj.docstring.value)

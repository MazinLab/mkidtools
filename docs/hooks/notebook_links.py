"""MkDocs hook: make relative links inside tutorial notebooks work on the docs site.

The notebooks link to other documentation pages by file path (``../background/s21-model.md``),
which is what works when a notebook is viewed on GitHub or opened in Jupyter. mkdocs-jupyter
renders notebooks to HTML without rewriting those links, so on the site they would point at
``.md`` files that do not exist there. This hook rewrites every relative ``href`` in a rendered
notebook page to the URL of the page (or static file) it names.
"""

from __future__ import annotations

import posixpath
import re

from mkdocs.utils import get_relative_url

_HREF = re.compile(r'href="(?!https?:|mailto:|#|/)([^"#]+)(#[^"]*)?"')


def on_page_content(html, page, config, files):  # noqa: D103
    if not page.file.src_uri.endswith(".ipynb"):
        return html
    base = posixpath.dirname(page.file.src_uri)

    def fix(match: re.Match[str]) -> str:
        target, anchor = match.group(1), match.group(2) or ""
        resolved = posixpath.normpath(posixpath.join(base, target))
        file = files.get_file_from_path(resolved)
        if file is None:
            return match.group(0)
        return f'href="{get_relative_url(file.url, page.url)}{anchor}"'

    return _HREF.sub(fix, html)

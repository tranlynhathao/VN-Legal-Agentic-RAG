"""The demo page, shared by the FastAPI server and the static build for GitHub Pages.

The server serves web/ under /static/ and answers the API on the same origin. The static build serves the same
files from a sub-path and points the page at the API on another origin, so opening the page wakes no server.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from markdown_it import MarkdownIt

MD = MarkdownIt("commonmark", {"html": False}).enable("table")
ASSET = re.compile(r'((?:href|src)=")/static/([\w./-]+\.(?:css|js|svg))"')


def render_page(web: Path, api: str = "") -> str:
    """index.html with a content hash on each local asset, so a redeploy is never served stale CSS or JS.

    With `api`, the page is rewritten for static hosting: asset paths become relative, and the page sends its
    questions and searches to `api`.
    """
    prefix = "static/" if api else "/static/"

    def stamp(m: re.Match) -> str:
        digest = hashlib.sha256((web / m.group(2)).read_bytes()).hexdigest()[:10]
        return f'{m.group(1)}{prefix}{m.group(2)}?v={digest}"'

    page = ASSET.sub(stamp, (web / "index.html").read_text(encoding="utf-8"))
    if api:
        page = page.replace('href="/static/', 'href="static/').replace('src="/architecture.svg"', 'src="architecture.svg"')
        page = page.replace('<html lang="vi"', f'<html lang="vi" data-api="{api.rstrip("/")}"', 1)
    return page


def render_markdown(path: Path, drop: str | None = None) -> str:
    """Render a markdown file; `drop` removes one section (the page shows that part itself)."""
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    if drop:
        text = re.sub(rf"(?ms)^{re.escape(drop)}\n.*?(?=^#{{1,3}} |\Z)", "", text)
    return MD.render(text)


def load_meta(web: Path) -> dict:
    """The published snapshot: corpus size, newest document and the sample questions."""
    return json.loads((web / "meta.json").read_text(encoding="utf-8"))


REPORT = "eval/REPORT.md"
ARCHITECTURE = "docs/ARCHITECTURE_DEMO.md"
ARCHITECTURE_DROP = "### Dùng như một MCP server"

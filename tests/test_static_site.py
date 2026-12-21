"""The static build for GitHub Pages: every asset the page links must exist, and nothing may point at the site root."""

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
API = "https://example--vn-legal-assistant-web.modal.run"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_static", ROOT / "deploy" / "build_static.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_static_site_is_self_contained(tmp_path):
    out = tmp_path / "site"
    load_builder().build(API, out)
    page = (out / "index.html").read_text(encoding="utf-8")

    assert f'data-api="{API}"' in page
    # a GitHub project page lives under /<repo>/, so a root-absolute path would miss
    assert not re.search(r'(?:href|src)="/(?!/)', page)
    for ref in re.findall(r'(?:href|src)="((?:static/)?[\w./-]+?)(?:\?v=[0-9a-f]+)?(?:#[\w-]+)?"', page):
        if ref.startswith(("http", "#")) or "." not in ref:
            continue
        assert (out / ref).exists(), ref

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["documents"] > 0 and meta["examples"]
    for name in ("report.json", "architecture.json"):
        assert json.loads((out / name).read_text(encoding="utf-8"))["html"]
    assert "Dùng như một MCP server" not in (out / "architecture.json").read_text(encoding="utf-8")


def test_server_page_keeps_root_paths():
    from vnlaw.webpage import render_page

    page = render_page(ROOT / "web")
    assert "data-api" not in page
    assert re.search(r'href="/static/app\.css\?v=[0-9a-f]{10}"', page)


def test_css_fonts_are_relative():
    css = (ROOT / "web" / "app.css").read_text(encoding="utf-8")
    assert "url(/" not in css.replace('url("/', "url(/")

"""Build the demo page as a static site for GitHub Pages; questions and searches go to the API on Modal.

Opening the static page costs nothing: the server on Modal starts only when a visitor starts typing or asks.

    python deploy/build_static.py --api https://<workspace>--vn-legal-assistant-web.us-east.modal.run --out _site

Needs only markdown-it-py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vnlaw.webpage import ARCHITECTURE, ARCHITECTURE_DROP, REPORT, render_markdown, render_page  # noqa: E402


def build(api: str, out: Path) -> None:
    web = ROOT / "web"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(web, out / "static", ignore=shutil.ignore_patterns("index.html", "meta.json"))
    (out / "index.html").write_text(render_page(web, api=api), encoding="utf-8")
    shutil.copy(web / "meta.json", out / "meta.json")
    shutil.copy(ROOT / "docs" / "diagrams" / "architecture.svg", out / "architecture.svg")
    pages = {
        "report.json": render_markdown(ROOT / REPORT),
        "architecture.json": render_markdown(ROOT / ARCHITECTURE, ARCHITECTURE_DROP),
    }
    for name, html in pages.items():
        (out / name).write_text(json.dumps({"html": html}, ensure_ascii=False), encoding="utf-8")
    (out / ".nojekyll").write_text("")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--api", required=True, help="origin of the FastAPI server, e.g. the Modal URL")
    ap.add_argument("--out", type=Path, default=ROOT / "_site")
    args = ap.parse_args()
    build(args.api, args.out)
    print(f"static site written to {args.out}")


if __name__ == "__main__":
    main()

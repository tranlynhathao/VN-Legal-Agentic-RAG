"""MCP server exposing the legal index as read-only tools.

Run locally over stdio (for Claude Desktop, Claude Code, Cursor …):
  VNLAW_INDEX=/path/to/index uv run vnlaw-mcp

The hosted demo serves the same three tools over streamable HTTP at <demo-url>/mcp/ (see app.py).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from mcp.server.fastmcp import FastMCP

from .retrieval import LegalIndex

mcp = FastMCP("vn-legal")
_shared: LegalIndex | None = None


def use_index(idx: LegalIndex) -> None:
    """Serve an index the host process already loaded instead of loading a second copy."""
    global _shared
    _shared = idx


def index() -> LegalIndex:
    return _shared if _shared is not None else _load()


@lru_cache(maxsize=1)
def _load() -> LegalIndex:
    root = os.environ.get("VNLAW_INDEX", "index")
    return LegalIndex(root, device=os.environ.get("VNLAW_DEVICE", "cpu"), rerank=os.environ.get("VNLAW_RERANK", "0") == "1")


@mcp.tool()
def search_law(query: str, document: str = "", top_k: int = 5) -> str:
    """Search Vietnamese laws, codes, ordinances and decrees in force for the articles relevant to a question.

    Args:
        query: what to look for, in Vietnamese, e.g. "thời gian thử việc tối đa".
        document: optional name or number of one document to search in, e.g. "Bộ luật Lao động" or "168/2024/NĐ-CP".
        top_k: number of articles to return (1-10).
    """
    idx = index()
    docs = idx.find_documents(document) if document else None
    hits, trace = idx.search(query, k=max(1, min(top_k, 10)), documents=docs or None)
    return json.dumps({"results": [h.to_dict(max_chars=2500) for h in hits], "latency_ms": trace["total_ms"]}, ensure_ascii=False)


@mcp.tool()
def get_article(document: str, article: str) -> str:
    """Return the full text of one article (Điều) of a Vietnamese legal document.

    Args:
        document: name or number of the document, e.g. "Bộ luật Dân sự" or "91/2015/QH13".
        article: the article number, e.g. "357".
    """
    hits = index().get_article(document, article)
    return json.dumps({"results": [h.to_dict() for h in hits]}, ensure_ascii=False)


@mcp.tool()
def document_status(document: str) -> str:
    """Return the validity status of a Vietnamese legal document and the documents that amend, replace or guide it.

    Args:
        document: name or number of the document, e.g. "Luật Đất đai" or "31/2024/QH15".
    """
    status = index().document_status(document)
    return json.dumps(status or {"error": "document not found"}, ensure_ascii=False)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()

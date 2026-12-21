"""Web demo: Vietnamese legal assistant (agentic RAG) with cited answers, live agent steps, lookup, evals and MCP.

    uv run uvicorn app:app --port 7860

Environment:
  VNLAW_INDEX        index directory; downloaded from VNLAW_INDEX_REPO when missing
  VNLAW_INDEX_REPO   Hugging Face dataset repo holding the index (default below)
  LLM_MODEL, LLM_BASE_URL, LLM_API_KEY, LLM_REASONING_EFFORT   any OpenAI-compatible chat endpoint
  VNLAW_RERANK       1 to rerank with the cross-encoder by default (needs a GPU to be fast), 0 (default) to skip
  VNLAW_QUESTIONS_PER_HOUR, VNLAW_QUESTIONS_PER_DAY   LLM questions allowed per client per hour (15) and in total per day (200)
  VNLAW_TRUSTED_PROXIES   proxies in front of the app that append to X-Forwarded-For (0: use the socket peer).
                          Set it behind such a proxy, or every visitor shares one quota (Modal needs 0).
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).parent / "src"))  # runs from a plain checkout too

from vnlaw import mcp_server
from vnlaw.agent import LegalAgent, LLMConfig
from vnlaw.ratelimit import QuestionQuota, client_id
from vnlaw.retrieval import LegalIndex, load_stats
from vnlaw.webpage import ARCHITECTURE, ARCHITECTURE_DROP, REPORT, load_meta, render_markdown, render_page

ROOT = Path(__file__).parent
WEB = ROOT / "web"
INDEX_DIR = Path(os.environ.get("VNLAW_INDEX", ROOT / "index"))
INDEX_REPO = os.environ.get("VNLAW_INDEX_REPO", "nhathao-tran/VN-Legal-Index")
QUOTA = QuestionQuota(
    per_client=int(os.environ.get("VNLAW_QUESTIONS_PER_HOUR", 15)),
    daily_total=int(os.environ.get("VNLAW_QUESTIONS_PER_DAY", 200)),
)
# proxies in front of the app that append to X-Forwarded-For; 0 means the socket peer is the caller
TRUSTED_PROXIES = int(os.environ.get("VNLAW_TRUSTED_PROXIES", 0))
QUOTA_MESSAGES = {
    "client": "Bạn đã gửi quá nhiều câu hỏi trong một giờ qua. Hãy thử lại sau ít phút, hoặc dùng mục Tra cứu điều luật (không giới hạn).",
    "daily": "Bản demo đã dùng hết lượt hỏi của hôm nay. Hãy quay lại vào ngày mai, hoặc dùng mục Tra cứu điều luật.",
}
EXAMPLES = load_meta(WEB)["examples"]

if not (INDEX_DIR / "emb.npy").exists():
    from huggingface_hub import snapshot_download

    snapshot_download(INDEX_REPO, repo_type="dataset", local_dir=INDEX_DIR)

INDEX = LegalIndex(INDEX_DIR, device=os.environ.get("VNLAW_DEVICE", "cpu"), rerank=os.environ.get("VNLAW_RERANK", "0") == "1")
INDEX.warm_up()
STATS = load_stats(INDEX_DIR)
CONFIG = LLMConfig.from_env()
AGENT = LegalAgent(INDEX, CONFIG) if CONFIG else None

# the three read-only tools over MCP (streamable HTTP), sharing this process's index
mcp_server.use_index(INDEX)
mcp_server.mcp.settings.streamable_http_path = "/"
mcp_server.mcp.settings.stateless_http = True
mcp_server.mcp.settings.json_response = True
# DNS-rebinding protection admits only localhost; a public deployment names its own host(s)
_security = mcp_server.mcp.settings.transport_security
for _host in filter(None, (h.strip() for h in os.environ.get("VNLAW_PUBLIC_HOSTS", "").split(","))):
    _security.allowed_hosts.append(_host)
    _security.allowed_origins.append(f"https://{_host}")
MCP_APP = mcp_server.mcp.streamable_http_app()


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with mcp_server.mcp.session_manager.run():
        yield


app = FastAPI(title="Trợ lý pháp luật Việt Nam", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
# the static page on GitHub Pages calls the API from another origin
CORS_ORIGINS = [o.strip() for o in os.environ.get("VNLAW_CORS_ORIGINS", "").split(",") if o.strip()]
if CORS_ORIGINS:
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.mount("/mcp", MCP_APP)
app.mount("/static", StaticFiles(directory=WEB), name="static")


def with_changes(sources: dict[str, dict]) -> dict[str, dict]:
    """Attach the documents that amended, replaced or repealed each source's document."""
    for s in sources.values():
        s["changes"] = INDEX.changes_to(s["doc_id"]) if s.get("doc_id") else []
    return sources


def newest_issued() -> str:
    dates = INDEX.docs["ngay_ban_hanh"].dropna().astype(str)
    parsed = [(d[6:10], d[3:5], d[0:2], d) for d in dates if len(d) == 10 and d[2] == "/"]
    return max(parsed)[3] if parsed else ""


META = {
    "documents": STATS.get("documents", 0),
    "articles": STATS.get("articles", 0),
    "newest": newest_issued(),
    "model": CONFIG.model if CONFIG else None,
    "examples": EXAMPLES,
    "rerank_default": INDEX.use_rerank,
    "per_hour": QUOTA.per_client,
}


PAGE = render_page(WEB)


@app.get("/")
def index_page() -> HTMLResponse:
    return HTMLResponse(PAGE, headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health() -> dict:
    """Cheap request the static page sends when a visitor starts typing, so the server is awake by the time they ask."""
    return {"ok": True}


@app.get("/api/meta")
def meta() -> dict:
    return META


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class Turn(BaseModel):
    role: str
    content: str = Field(max_length=4000)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    history: list[Turn] = Field(default_factory=list, max_length=12)


def result_payload(result) -> dict:
    return {
        "answer": result.answer,
        "sources": with_changes(result.sources),
        "steps": result.steps,
        "flags": result.flags,
        "usage": result.usage,
        "latency_ms": round(result.latency_ms),
        "citations": result.citations,
    }


def retrieval_only(question: str) -> Iterator[str]:
    """Without an LLM, return the most relevant articles."""
    t = time.perf_counter()
    hits, trace = INDEX.search(question, k=5)
    sources = {f"S{i + 1}": h.to_dict() for i, h in enumerate(hits)}
    step = {
        "type": "tool",
        "name": "search_law",
        "args": {"query": question},
        "ms": trace["total_ms"],
        "results": [h.ref for h in hits],
    }
    yield sse("step", step)
    refs = "\n".join(f"- [S{i + 1}] {h.ref}: {h.title}" for i, h in enumerate(hits))
    yield sse(
        "result",
        {
            "answer": f"Bản demo này chưa được cấu hình mô hình ngôn ngữ, nên chỉ trả về các Điều liên quan nhất:\n\n{refs}",
            "sources": with_changes(sources),
            "steps": [step],
            "flags": [],
            "usage": {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0},
            "latency_ms": round((time.perf_counter() - t) * 1000),
            "citations": {"ok": True},
        },
    )


@app.post("/api/ask")
def ask(body: Question, request: Request):
    question = body.question.strip()
    if AGENT is None:
        return StreamingResponse(retrieval_only(question), media_type="text/event-stream")

    # the quota lives on the server: reloading the page does not reset it
    peer = request.client.host if request.client else None
    refused = QUOTA.take(client_id(dict(request.headers), peer, TRUSTED_PROXIES))
    if refused:
        return JSONResponse({"error": "quota", "message": QUOTA_MESSAGES[refused]}, status_code=429)

    history = [t.model_dump() for t in body.history if t.role in ("user", "assistant")]

    def stream() -> Iterator[str]:
        yield sse("received", {})
        try:
            for kind, payload in AGENT.run(question, history):
                yield sse("step", payload) if kind == "step" else sse("result", result_payload(payload))
        except Exception as exc:  # surface provider errors (quota, network) instead of hanging
            yield sse("error", {"message": f"Không gọi được mô hình ngôn ngữ ({type(exc).__name__}). Hãy thử lại sau ít phút."})

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/api/search")
def search(q: str, document: str = "", rerank: bool = False) -> dict:
    q = q.strip()[:500]
    if not q:
        return {"results": [], "timing": {}}
    docs = INDEX.find_documents(document) if document.strip() else None
    if document.strip() and not docs:
        return {"results": [], "timing": {}, "error": "document_not_found"}
    hits, trace = INDEX.search(q, k=8, documents=docs, rerank=rerank)
    results = with_changes({f"#{i + 1}": h.to_dict() for i, h in enumerate(hits)})
    return {"results": list(results.values()), "timing": {k: round(v) for k, v in trace.items() if k.endswith("_ms")}}


@app.get("/api/report")
def report() -> dict:
    return {"html": render_markdown(ROOT / REPORT)}


@app.get("/api/architecture")
def architecture() -> dict:
    return {"html": render_markdown(ROOT / ARCHITECTURE, drop=ARCHITECTURE_DROP)}


@app.get("/architecture.svg")
def architecture_svg() -> FileResponse:
    return FileResponse(
        ROOT / "docs" / "diagrams" / "architecture.svg", media_type="image/svg+xml", headers={"Cache-Control": "no-cache"}
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 7860)))

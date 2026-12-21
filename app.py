"""Gradio demo: Vietnamese legal assistant (agentic RAG) with citations, trace and evals.

Environment:
  VNLAW_INDEX        index directory; downloaded from VNLAW_INDEX_REPO when missing
  VNLAW_INDEX_REPO   Hugging Face dataset repo holding the index (default below)
  LLM_MODEL, LLM_BASE_URL, LLM_API_KEY   any OpenAI-compatible chat endpoint
  VNLAW_RERANK       1 to rerank with the cross-encoder (needs a GPU to be fast), 0 (default) to skip
  VNLAW_QUESTIONS_PER_HOUR, VNLAW_QUESTIONS_PER_DAY   LLM questions allowed per client per hour (15) and in total per day (200)
  VNLAW_TRUSTED_PROXIES   proxies in front of the app that append to X-Forwarded-For (0: use the socket peer).
                          Set it when deployed behind a proxy (Hugging Face Spaces), or every visitor shares one quota.
"""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent / "src"))  # the Space runs from a plain checkout

from vnlaw.agent import LegalAgent, LLMConfig
from vnlaw.ratelimit import QuestionQuota, client_id
from vnlaw.retrieval import LegalIndex, load_stats

ROOT = Path(__file__).parent
INDEX_DIR = Path(os.environ.get("VNLAW_INDEX", ROOT / "index"))
INDEX_REPO = os.environ.get("VNLAW_INDEX_REPO", "nhathao-tran/VN-Legal-Index")
QUOTA = QuestionQuota(
    per_client=int(os.environ.get("VNLAW_QUESTIONS_PER_HOUR", 15)),
    daily_total=int(os.environ.get("VNLAW_QUESTIONS_PER_DAY", 200)),
)
# proxies in front of the app that append to X-Forwarded-For; 0 means the socket peer is the caller
TRUSTED_PROXIES = int(os.environ.get("VNLAW_TRUSTED_PROXIES", 0))
QUOTA_MESSAGES = {
    "client": "Bạn đã hỏi quá nhiều trong một giờ qua. Hãy thử lại sau ít phút, hoặc dùng tab Tra cứu điều luật (không giới hạn).",
    "daily": "Bản demo đã dùng hết lượt hỏi của hôm nay. Hãy quay lại vào ngày mai, hoặc dùng tab Tra cứu điều luật.",
}

if not (INDEX_DIR / "emb.npy").exists():
    from huggingface_hub import snapshot_download

    snapshot_download(INDEX_REPO, repo_type="dataset", local_dir=INDEX_DIR)

INDEX = LegalIndex(INDEX_DIR, device=os.environ.get("VNLAW_DEVICE", "cpu"), rerank=os.environ.get("VNLAW_RERANK", "0") == "1")
INDEX.warm_up()
STATS = load_stats(INDEX_DIR)
CONFIG = LLMConfig.from_env()
AGENT = LegalAgent(INDEX, CONFIG) if CONFIG else None

EXAMPLES = [
    "Thời gian thử việc tối đa đối với công việc cần trình độ đại học là bao lâu?",
    "Người lao động nghỉ việc không báo trước thì có phải bồi thường không?",
    "Đi xe máy vượt đèn đỏ bị phạt bao nhiêu tiền?",
    "Điều kiện để được nhận con nuôi là gì?",
    "Tuổi nghỉ hưu của lao động nữ năm 2026 là bao nhiêu?",
    "Thời hiệu khởi kiện yêu cầu chia di sản thừa kế là bao lâu?",
]

STATUS_STYLE = {
    "Còn hiệu lực": "ok",
    "Hết hiệu lực một phần": "warn",
    "Chưa có hiệu lực": "info",
}

CSS = """
.src-card{border:1px solid var(--border-color-primary);border-radius:10px;padding:10px 12px;margin-bottom:8px;background:var(--background-fill-secondary)}
.src-head{display:flex;gap:8px;align-items:baseline;flex-wrap:wrap}
.src-id{font-weight:700;font-family:ui-monospace,monospace;color:var(--color-accent)}
.src-ref{font-weight:600}
.badge{font-size:12px;padding:1px 8px;border-radius:999px;border:1px solid currentColor}
.badge.ok{color:#15803d}.badge.warn{color:#b45309}.badge.info{color:#1d4ed8}
.src-text{font-size:13px;white-space:pre-wrap;max-height:180px;overflow:auto;margin-top:6px;opacity:.9}
.metric-row{display:flex;gap:16px;flex-wrap:wrap;font-size:13px}
.metric-row b{font-variant-numeric:tabular-nums}
.flag{color:#b91c1c;font-size:13px}
"""


def card_text(source: dict, limit: int = 1500) -> str:
    """Short articles in full; for a long one, the clause that matched the question."""
    text, excerpt = source["text"], source.get("excerpt") or ""
    if len(text) <= limit or not excerpt:
        return text[:limit]
    return f"… {excerpt[:limit]} …"


def source_cards(sources: dict[str, dict], scores: bool = False) -> str:
    if not sources:
        return "<p><i>Chưa có nguồn.</i></p>"
    out = []
    for sid, s in sources.items():
        badge = STATUS_STYLE.get(s["status"], "info")
        score = f'<span style="font-size:12px;opacity:.7">score {s["score"]:.3f}</span>' if scores else ""
        out.append(
            f'<div class="src-card"><div class="src-head"><span class="src-id">{html.escape(sid)}</span>'
            f'<span class="src-ref">{html.escape(s["ref"])}</span><span class="badge {badge}">{html.escape(s["status"])}</span>{score}</div>'
            f'<div style="font-size:13px;margin-top:2px">{html.escape(s["title"])}</div>'
            f'<div class="src-text">{html.escape(card_text(s))}</div></div>'
        )
    return "".join(out)


def trace_rows(steps: list[dict]) -> list[list]:
    rows = []
    for s in steps:
        if s.get("type") == "llm":
            rows.append([f"LLM #{s['step']}", f"{s['tool_calls']} lời gọi công cụ" if s["tool_calls"] else "trả lời", s["ms"]])
        else:
            args = ", ".join(f"{k}={v!r}" for k, v in s.get("args", {}).items())
            found = "; ".join(s.get("results", [])[:3]) if s.get("results") else ""
            rows.append([s["name"], f"{args}  →  {found}" if found else args, s["ms"]])
    return rows


def metrics_html(result) -> str:
    u = result.usage
    flags = "".join(f'<div class="flag">⚠ {html.escape(f)}</div>' for f in result.flags)
    return (
        f'<div class="metric-row"><span>Độ trễ <b>{result.latency_ms / 1000:.1f}s</b></span>'
        f"<span>Lượt gọi LLM <b>{u.get('llm_calls', 0)}</b></span>"
        f"<span>Token vào/ra <b>{u.get('prompt_tokens', 0):,}/{u.get('completion_tokens', 0):,}</b></span>"
        f"<span>Nguồn <b>{len(result.sources)}</b></span>"
        f"<span>Trích dẫn hợp lệ <b>{'có' if result.citations.get('ok') else 'không'}</b></span></div>{flags}"
    )


def chat(message: str, history: list[dict], request: gr.Request):
    history = history + [{"role": "user", "content": message}]
    if AGENT is None:
        hits, trace = INDEX.search(message, k=5)
        sources = {f"S{i + 1}": h.to_dict() for i, h in enumerate(hits)}
        refs = "\n".join(f"- [S{i + 1}] {h.ref}: {h.title}" for i, h in enumerate(hits))
        history.append(
            {
                "role": "assistant",
                "content": f"Bản demo này chưa được cấu hình LLM, nên chỉ trả về các Điều liên quan nhất:\n\n{refs}",
            }
        )
        yield history, source_cards(sources), [["search_law", message, trace["total_ms"]]], ""
        return

    # the quota lives on the server: reloading the page does not reset it
    headers = dict(request.headers) if request else None
    peer = request.client.host if request and request.client else None
    refused = QUOTA.take(client_id(headers, peer, TRUSTED_PROXIES))
    if refused:
        history.append({"role": "assistant", "content": QUOTA_MESSAGES[refused]})
        yield history, gr.skip(), gr.skip(), gr.skip()
        return

    history.append({"role": "assistant", "content": "⏳ Đang tra cứu…"})
    steps: list[dict] = []
    prior = [h for h in history[:-2] if h["role"] in ("user", "assistant")]
    try:
        for kind, payload in AGENT.run(message, prior):
            if kind == "step":
                steps.append(payload)
                if payload.get("type") == "tool":
                    history[-1]["content"] = (
                        f"⏳ Đang tra cứu: `{payload['name']}` {json.dumps(payload.get('args', {}), ensure_ascii=False)}"
                    )
                yield history, gr.skip(), trace_rows(steps), gr.skip()
            else:
                history[-1]["content"] = payload.answer or "Không có câu trả lời."
                yield history, source_cards(payload.sources), trace_rows(payload.steps), metrics_html(payload)
    except Exception as exc:  # surface provider errors (quota, network) instead of hanging
        history[-1]["content"] = (
            f"Lỗi khi gọi mô hình ngôn ngữ: {type(exc).__name__}. Có thể đã hết hạn mức miễn phí; hãy thử lại sau."
        )
        yield history, gr.skip(), trace_rows(steps), gr.skip()


def search_ui(query: str, document: str, rerank: bool):
    if not query.strip():
        return "", ""
    docs = INDEX.find_documents(document) if document.strip() else None
    if document.strip() and not docs:
        return "<p>Không tìm thấy văn bản khớp với tên đã nhập.</p>", ""
    hits, trace = INDEX.search(query, k=8, documents=docs, rerank=rerank)
    sources = {f"#{i + 1}": h.to_dict() for i, h in enumerate(hits)}
    timing = " · ".join(f"{k.replace('_ms', '')} {v:.0f} ms" for k, v in trace.items() if k.endswith("_ms"))
    return source_cards(sources, scores=True), f"<div class='metric-row'>{timing}</div>"


# -- tools exposed through the Space's MCP endpoint ----------------------------------------
def search_law(query: str, document: str = "", top_k: int = 5) -> str:
    """Search Vietnamese laws, codes, ordinances and decrees in force for articles relevant to a question.

    Args:
        query: what to look for, in Vietnamese, e.g. "thời gian thử việc tối đa".
        document: optional name or number of one document, e.g. "Bộ luật Lao động" or "168/2024/NĐ-CP".
        top_k: number of articles to return (1-10).
    """
    docs = INDEX.find_documents(document) if document else None
    hits, _ = INDEX.search(query, k=max(1, min(int(top_k), 10)), documents=docs or None)
    return json.dumps([h.to_dict(max_chars=2500) for h in hits], ensure_ascii=False)


def get_article(document: str, article: str) -> str:
    """Return the full text of one article (Điều) of a Vietnamese legal document.

    Args:
        document: name or number of the document, e.g. "Bộ luật Dân sự" or "91/2015/QH13".
        article: the article number, e.g. "357".
    """
    return json.dumps([h.to_dict() for h in INDEX.get_article(document, article)], ensure_ascii=False)


def document_status(document: str) -> str:
    """Return the validity status of a Vietnamese legal document and the documents that amend, replace or guide it.

    Args:
        document: name or number of the document, e.g. "Luật Đất đai" or "31/2024/QH15".
    """
    return json.dumps(INDEX.document_status(document) or {"error": "not found"}, ensure_ascii=False)


def eval_markdown() -> str:
    p = ROOT / "eval" / "REPORT.md"
    return p.read_text() if p.exists() else "Chưa có kết quả đánh giá."


INTRO = f"""
# ⚖️ Trợ lý pháp luật Việt Nam
Hỏi đáp có trích dẫn trên **{STATS.get("documents", 0):,} văn bản** (Hiến pháp, Bộ luật, Luật, Pháp lệnh, Nghị định chưa hết hiệu lực toàn bộ),
**{STATS.get("articles", 0):,} Điều**. Agent tự quyết định tra cứu gì, kiểm tra hiệu lực văn bản và chỉ trả lời từ nguồn đã lấy được.
<span style="opacity:.75">Dữ liệu: vbpl.vn (Bộ Tư pháp) qua bộ dữ liệu mở CC BY 4.0. Thông tin chỉ để tham khảo, không thay thế tư vấn pháp lý. Câu hỏi được gửi tới OpenAI để trả lời: đừng nhập thông tin cá nhân.</span>
"""

with gr.Blocks(title="Trợ lý pháp luật Việt Nam") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("Hỏi đáp"):
        if AGENT is None:
            gr.Markdown("> Chưa cấu hình LLM: tab này chỉ trả về các Điều liên quan. Tab **Tra cứu** vẫn hoạt động đầy đủ.")
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=520, label="Hội thoại", buttons=["copy"])
                box = gr.Textbox(
                    placeholder="Ví dụ: Thời gian thử việc tối đa là bao lâu?",
                    label="Câu hỏi (Enter để gửi)",
                    lines=1,
                    max_lines=4,
                )
                with gr.Row():
                    send = gr.Button("Hỏi", variant="primary")
                    clear = gr.Button("Xóa hội thoại")
                gr.Examples(EXAMPLES, inputs=box, label="Câu hỏi mẫu")
            with gr.Column(scale=2):
                metrics = gr.HTML()
                sources = gr.HTML(label="Nguồn trích dẫn")
                trace = gr.Dataframe(
                    headers=["Bước", "Chi tiết", "ms"], label="Các bước agent", wrap=True, column_widths=["22%", "63%", "15%"]
                )
        outputs = [chatbot, sources, trace, metrics]
        # UI handlers stay off the public API and the MCP server: only the three read-only tools below are exposed
        send.click(chat, [box, chatbot], outputs, api_visibility="private").then(lambda: "", None, box, api_visibility="private")
        box.submit(chat, [box, chatbot], outputs, api_visibility="private").then(lambda: "", None, box, api_visibility="private")
        clear.click(lambda: ([], "", [], ""), None, [chatbot, sources, trace, metrics], api_visibility="private")
    with gr.Tab("Tra cứu điều luật"):
        gr.Markdown(
            "Tìm kiếm vector (Vietnamese_Embedding), không cần LLM. Bật **Rerank** để dùng hybrid BM25 + vector rồi xếp hạng lại bằng cross-encoder: tốt hơn trên benchmark Zalo nhưng chậm trên CPU (khoảng 20–60 giây)."
        )
        with gr.Row():
            q = gr.Textbox(label="Nội dung cần tìm", scale=3)
            doc = gr.Textbox(label="Trong văn bản (tùy chọn)", placeholder="Bộ luật Lao động / 168/2024/NĐ-CP", scale=2)
            rr = gr.Checkbox(value=INDEX.use_rerank, label="Rerank (chậm trên CPU)")
        go = gr.Button("Tìm", variant="primary")
        timing = gr.HTML()
        results = gr.HTML()
        go.click(search_ui, [q, doc, rr], [results, timing], api_visibility="private")
        q.submit(search_ui, [q, doc, rr], [results, timing], api_visibility="private")
    with gr.Tab("Đánh giá"):
        gr.Markdown(eval_markdown())
    with gr.Tab("Kiến trúc & MCP"):
        gr.Markdown(
            (ROOT / "docs" / "ARCHITECTURE_DEMO.md").read_text() if (ROOT / "docs" / "ARCHITECTURE_DEMO.md").exists() else ""
        )

    gr.api(search_law)
    gr.api(get_article)
    gr.api(document_status)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(
        mcp_server=True,
        css=CSS,
        theme=gr.themes.Soft(primary_hue="indigo"),
    )

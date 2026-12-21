"""Serve the web demo (FastAPI + one static page + MCP) on Modal: one CPU container that starts on the first visit and stops when idle.

The index and the embedding model are baked into the image, so a cold start only loads them from disk.

    modal secret create vnlaw-openai LLM_API_KEY=...   # once; questions are answered by OpenAI
    modal deploy deploy/modal_app.py
"""

from __future__ import annotations

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
INDEX_REPO = "nhathao-tran/VN-Legal-Index"
MODELS = ["AITeamVN/Vietnamese_Embedding"]


def bake() -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(INDEX_REPO, repo_type="dataset", local_dir="/index")
    for name in MODELS:
        snapshot_download(name)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch==2.16.0", index_url="https://download.pytorch.org/whl/cpu")  # CPU wheels, no CUDA
    .uv_pip_install(requirements=[str(ROOT / "requirements.txt")])
    .env({"HF_HOME": "/hf", "VNLAW_INDEX": "/index", "TOKENIZERS_PARALLELISM": "false"})
    .run_function(bake)
    .add_local_file(ROOT / "app.py", "/app/app.py")
    .add_local_dir(ROOT / "src", "/app/src")
    .add_local_dir(ROOT / "web", "/app/web")
    .add_local_file(ROOT / "docs" / "diagrams" / "architecture.svg", "/app/docs/diagrams/architecture.svg")
    .add_local_file(ROOT / "docs" / "ARCHITECTURE_DEMO.md", "/app/docs/ARCHITECTURE_DEMO.md")
    .add_local_file(ROOT / "eval" / "REPORT.md", "/app/eval/REPORT.md")
)

app = modal.App("vn-legal-assistant", image=image)
SETTINGS = {
    "LLM_MODEL": "gpt-6-luna",
    "LLM_BASE_URL": "https://api.openai.com/v1",
    "LLM_REASONING_EFFORT": "none",
    "LLM_PRICE_IN": "0.10",
    "LLM_PRICE_OUT": "0.50",
    "VNLAW_QUESTIONS_PER_HOUR": "15",
    "VNLAW_QUESTIONS_PER_DAY": "200",
    # Modal hands the app the visitor's own address as the socket peer and strips X-Forwarded-For
    "VNLAW_TRUSTED_PROXIES": "0",
    # the MCP endpoint accepts requests addressed to this host (it refuses unknown Host headers)
    "VNLAW_PUBLIC_HOSTS": "tranlynhathao--vn-legal-assistant-web.us-east.modal.run",
    # the static page on GitHub Pages calls the API from this origin
    "VNLAW_CORS_ORIGINS": "https://tranlynhathao.github.io",
}


@app.function(
    cpu=2,
    memory=4096,
    secrets=[modal.Secret.from_dict(SETTINGS), modal.Secret.from_name("vnlaw-openai")],
    max_containers=1,  # the question quota is kept in memory, so every visitor must reach the same container
    scaledown_window=60,  # stop one idle minute after the last request
    timeout=600,
)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    import sys

    sys.path.insert(0, "/app")
    import app as demo_app

    return demo_app.app

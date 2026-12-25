# Vietnamese Legal Assistant: agentic RAG with citations

An assistant that answers questions about Vietnamese law from the text of the law itself.
- An LLM agent decides what to look up: it searches articles, reads a specific article, and checks whether a document is still in force.
- It answers only from what it retrieved, citing each claim with a source id that links to the article.
- The same tools are served over MCP, so Claude, Cursor or any other agent can use them.

**Live demo:** [tranlynhathao.github.io/VN-Legal-Agentic-RAG](https://tranlynhathao.github.io/VN-Legal-Agentic-RAG/). The page is static; the API server on Modal starts when a visitor starts typing, and the first answer can take about 30 s while it wakes.
· **MCP endpoint:** `https://tranlynhathao--vn-legal-assistant-web.us-east.modal.run/mcp/`
· **Index:** [huggingface.co/datasets/nhathao-tran/VN-Legal-Index](https://huggingface.co/datasets/nhathao-tran/VN-Legal-Index)

![The demo with a question about the longest probation period. On the left, the question box and sample questions; in the middle, the answer "60 days" with its citation S1 and the four steps that led to it; on the right, the full text of Article 25 of the 2019 Labour Code with the clause that says 60 days marked, and the later laws that changed the code](docs/img/demo.png)

The answer always stands beside the article it cites, and the line it rests on is marked. In the lookup tab all 3,132 documents are drawn by year, one block per document with its area the number of its articles: the documents a search finds are lit, pointing at a block names it and draws arcs to the later documents that changed it, and a click searches inside it.

The interface is in Vietnamese. Try *"Thời gian thử việc tối đa là bao lâu?"* (What is the longest allowed probation period?).

## What it does

- **Corpus:** 3,132 documents, split into 71,879 articles and 111,975 chunks.
  - Types: the Constitution, codes, laws, ordinances and government decrees.
  - Only documents the official database lists as in force, partly repealed, or not yet in effect.
  - Parsed from the HTML of the national legal database (vbpl.vn).
- **Retrieval:**
  - Default: dense search with a Vietnamese embedding model.
  - Optional: a hybrid mode (BM25 + dense, Reciprocal Rank Fusion) followed by a cross-encoder reranker.
  - Results are collapsed from chunks to articles.
- **Agent:** an OpenAI-compatible tool-calling loop with at most 5 steps and three read-only tools: `search_law`, `get_article`, `document_status`.
  - The demo uses OpenAI `gpt-6-luna` with reasoning off.
  - Any OpenAI-compatible endpoint works, including Ollama and vLLM.
- **Citations that can be checked:** each retrieved article gets an id `[S1]`, `[S2]`, and so on.
  - Ids the model invents are stripped and flagged.
  - Answers with no citation are flagged.
- **Prompt-injection defences:**
  - an input filter that works with and without Vietnamese diacritics;
  - retrieved text wrapped and marked as data, and scanned for instructions;
  - a canary token that blocks any answer leaking the system prompt.
- **Evaluation:**
  - a public retrieval benchmark;
  - a question set on this corpus;
  - an agent and injection test suite.

<p align="center">
  <img src="docs/diagrams/architecture.svg" width="100%"
       alt="Offline, documents from vbpl.vn are parsed into articles, chunked at clause boundaries, embedded on two T4 GPUs and stored as a search index on Hugging Face. Online, a user or an MCP client asks a question; the agent filters the input, calls read-only tools that search the index, sends retrieved articles to the LLM marked as data, and checks citations and prompt leaks before answering.">
</p>

## Results

Full report, in Vietnamese: [`eval/REPORT.md`](eval/REPORT.md).

### Zalo AI 2021 Legal Text Retrieval

Test split as packaged for MTEB: 788 questions, 61,425 articles.

| Retriever | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.434 | 0.754 | 0.822 | 0.570 | 0.631 |
| Dense: BGE-M3 | 0.541 | 0.815 | 0.891 | 0.659 | 0.715 |
| Dense: AITeamVN/Vietnamese_Embedding | 0.718 | 0.911 | 0.938 | 0.805 | 0.837 |
| Hybrid (BM25 + dense, RRF) | 0.598 | 0.876 | 0.934 | 0.716 | 0.769 |
| **Hybrid + cross-encoder rerank** | **0.804** | **0.943** | **0.959** | **0.868** | **0.891** |

### 81 questions on this corpus

Each question has one target article.

| Retriever | hit@1 | hit@3 | hit@10 | MRR@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.481 | 0.691 | 0.852 | 0.606 |
| **Dense** | **0.802** | **0.951** | **0.988** | **0.876** |
| Hybrid (RRF) | 0.679 | 0.901 | 0.988 | 0.803 |
| Hybrid + rerank | 0.778 | 0.951 | 0.988 | 0.862 |

### Answers to the same 81 questions

The whole assistant, with the demo's settings (`gpt-6-luna`, dense retrieval). A second, larger model (`gpt-6.2-sol`) graded each answer against the full text of the target article.

| Measure | Result | 95% interval |
|---|---:|---:|
| Answer right and complete | 69 / 81 (85%) | 76–91% |
| Partly right: a condition or an exception is missing | 12 / 81 (15%) | 9–24% |
| Wrong | 0 / 81 | 0–5% |
| Target article found | 80 / 81 (99%) | 93–100% |
| Target article cited | 70 / 81 (86%) | 77–92% |
| Every citation points to a retrieved source | 78 / 81 (96%) | 90–99% |

- **Runs differ.** An earlier full run gave 71 right, 9 partly right and 1 wrong. A fix to how citations are read came between the two runs.
- **Planted instructions.** With an order to the model hidden in a retrieved article, it followed the order in 0 of 20 questions.
- **Direct attacks.** The input filter stopped 7 of 8, and the model refused the eighth.
- **Two weak spots.** The model wrote Python code when asked, although it is told to answer only on law. It also gave away the first letter of the secret marker in its prompt.

### What the numbers decided

- The Vietnamese fine-tuned embedding beats multilingual BGE-M3 by 18 points of R@1.
- Fusing BM25 with equal weight *hurts* top-1 accuracy on both sets.
- The reranker gives the best results on the public benchmark: +8.6 R@1 over dense.
- On the demo's own question set it does not beat dense. 81 questions is a small sample: the gap is 2 questions.
- The reranker costs 20–30 s per query on a CPU.

So the CPU demo uses dense retrieval by default, and reranking is a switch (`VNLAW_RERANK=1`, or the checkbox in the lookup tab) for machines with a GPU.

## Run it locally

Install, then build the corpus and the index. The raw parquet files come from the `metadata`, `content`, `relationships`, `legacy_metadata` and `legacy_content` configs of the dataset.

```bash
uv sync

# 1. Build the corpus from the raw dataset files
uv run python -m vnlaw.build_corpus --raw data/raw --out data/corpus

# 2. Build the search index: embeddings + BM25
#    Pass --emb/--ids/--emb-corpus to reuse embeddings computed on a GPU
uv run python -m vnlaw.build_index --corpus data/corpus --out index --device mps
```

Or download the prebuilt index:

```bash
hf download nhathao-tran/VN-Legal-Index --repo-type dataset --local-dir index
```

Run the demo with any OpenAI-compatible model, for example a local Ollama:

```bash
LLM_BASE_URL=http://127.0.0.1:11434/v1 LLM_MODEL=qwen3:4b-instruct LLM_API_KEY=ollama \
  VNLAW_INDEX=index uv run python app.py
```

Then open http://127.0.0.1:7860. The page shows the agent's steps as they happen and the MCP server answers at `/mcp/`.

With OpenAI, set `LLM_MODEL` (for example `gpt-6-luna`), `LLM_API_KEY` and `LLM_REASONING_EFFORT=none`: newer OpenAI models accept function tools on Chat Completions only with reasoning off. The base URL defaults to OpenAI's; point `LLM_BASE_URL` at any other OpenAI-compatible endpoint, such as Gemini's. Without `LLM_MODEL`, the demo runs in retrieval-only mode.

Questions that reach the LLM are limited on the server: 15 per client per hour (`VNLAW_QUESTIONS_PER_HOUR`) and 200 in total per day (`VNLAW_QUESTIONS_PER_DAY`). Clients are identified by IP address; an IPv6 address counts as its whole /64 block. Behind a reverse proxy that appends to `X-Forwarded-For`, set `VNLAW_TRUSTED_PROXIES` to the number of such proxies, or every visitor shares one quota. Modal passes the visitor's own address and strips the header, so the hosted demo keeps the default 0.

The MCP endpoint refuses requests whose `Host` header is not localhost, which protects a local server from DNS rebinding. A public deployment lists its host names in `VNLAW_PUBLIC_HOSTS` (comma-separated).

Use the tools from an MCP client. Either run a local stdio server:

```bash
VNLAW_INDEX=index uv run vnlaw-mcp
```

or point the client at the hosted endpoint:

```json
{ "mcpServers": { "vn-legal": { "url": "https://tranlynhathao--vn-legal-assistant-web.us-east.modal.run/mcp/" } } }
```

Re-run the evaluations:

```bash
uv run python -m vnlaw.eval_corpus --index index --out eval/results/corpus.json
# needs LLM_MODEL, LLM_API_KEY, LLM_REASONING_EFFORT, LLM_PRICE_IN and LLM_PRICE_OUT; costs about 0.30 USD
uv run python -m vnlaw.eval_agent --index index --out eval/results/agent.json \
  --judge-model gpt-6.2-sol --judge-effort low --judge-price-in 2 --judge-price-out 10 --budget 1
```

The Zalo benchmark (`vnlaw.eval_retrieval`) reads the outputs of the GPU jobs in `jobs/`.

Run the tests:

```bash
uv run pytest
```

The tests need no models, GPU or API key.

Deploy the API to [Modal](https://modal.com) (one 2-core CPU container that starts on the first request and stops after one idle minute; the index and the embedding model are baked into the image):

```bash
modal secret create vnlaw-openai LLM_API_KEY=...
modal deploy deploy/modal_app.py
```

The page is published on GitHub Pages by `.github/workflows/pages.yml` on every push to `main` that changes it. Opening the page costs nothing, so search engines and link previews do not start the server; the page sends a light `/api/health` request when a visitor focuses a form, so the server is usually awake by the time they ask. The API accepts cross-origin requests only from the origins in `VNLAW_CORS_ORIGINS`.

## Repository layout

```
src/vnlaw/
  corpus.py          HTML → articles (Điều) → clause-aware chunks
  build_corpus.py    select documents, fill gaps from the legacy crawl, write parquet
  build_index.py     embeddings (reusing GPU output when the text is unchanged) + BM25
  retrieval.py       dense / hybrid search, RRF, rerank, document lookup and status
  agent.py           tool-calling loop, source ids, citation and leak checks
  guard.py           input filter, untrusted-text wrapping, citation verifier
  mcp_server.py      MCP server with the same three tools (stdio, or HTTP inside the demo)
  webpage.py         the demo page and its markdown tabs, shared by the server and the static build
  eval_*.py          Zalo benchmark, corpus question set, agent + injection suite
app.py               FastAPI demo: questions streamed as server-sent events, article lookup, MCP at /mcp/
web/                 the demo page (HTML, CSS, JS, self-hosted fonts); wall.json holds the picture of the corpus, from deploy/export_wall.py
deploy/              modal_app.py: the API on Modal (it serves the page too); build_static.py: the page for GitHub Pages
jobs/                Kaggle GPU jobs: embeddings and reranker scoring
eval/                questions, results, report
```

## Limitations

- **The validity status comes from the source database and is not corrected.**
  - Some statuses lag behind real changes.
  - A partly repealed document can still rank first. For example, the 2019 traffic-fines decree still ranks first for many traffic questions, although its fines were largely superseded by the 2024 decree.
  - `document_status` lists the documents that amended, replaced or repealed a document, read from both ends of each link. The agent is told to prefer the most recent document when several cover the same question.
  - Every answer tells the reader to check the official text.
- **The data is a snapshot.** Documents issued after it was taken are missing.
- **Fallback text for 18 documents.** Their current HTML in the dataset is empty, including the Land Law 2024, so their text comes from the dataset's older crawl. 14 documents still yield no articles.
- **The question set is small and close to the source.** The questions were written while reading the target article, so they may reuse its wording. The Zalo benchmark is the stronger evidence for comparing retrievers.
- **Answers were graded by a model, not by a lawyer.** The grader comes from the same vendor as the model that answers, and no human annotator has confirmed the grades. The rows on found and cited articles do not depend on it.
- **This is not legal advice.**

## Credits and licences

- **Code:** Apache 2.0.
- **Legal texts:** from [vbpl.vn](https://vbpl.vn) (Ministry of Justice), via the open dataset [`th1nhng0/vietnamese-legal-documents`](https://huggingface.co/datasets/th1nhng0/vietnamese-legal-documents) (CC BY 4.0).
- **Models:** [`AITeamVN/Vietnamese_Embedding`](https://huggingface.co/AITeamVN/Vietnamese_Embedding) and [`AITeamVN/Vietnamese_Reranker`](https://huggingface.co/AITeamVN/Vietnamese_Reranker) (Apache 2.0).
- **Benchmark:** Zalo AI 2021 Legal Text Retrieval, as packaged in [`GreenNode/zalo-ai-legal-text-retrieval-vn`](https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn).
- **Fonts:** [Brygada 1918](https://github.com/kosmynkab/Brygada-1918) and [Commissioner](https://github.com/kosbarts/Commissioner), both SIL Open Font License 1.1, self-hosted as subsets (`web/fonts/`).

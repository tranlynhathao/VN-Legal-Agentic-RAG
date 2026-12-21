# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

delegated: FastAPI serving one static page of plain HTML, CSS and JavaScript (no build step), with the agent's steps streamed to the page as server-sent events, and the three read-only tools served over MCP from the same app. The owner asked for "any strong stack, whatever is optimal"; this keeps the page fast to load and fully controlled, and the deployment a single container on Modal.

## Users

Two audiences, weighted equally (owner, 2026-12-21):
- People in Vietnam with a question about the law (labour, traffic fines, land, family, inheritance) who want an answer they can check against the article itself.
- Recruiters and engineers looking at the author's portfolio, who want to see at a glance what the agent did: what it searched, which articles it read, whether its citations hold, and how well retrieval was measured.

## Product Purpose

Answer questions about Vietnamese law only from the text of laws and decrees that are in force, cite the article behind every claim, and show which documents amend or repeal a cited one. Success: a reader can follow each claim to its article and see that the article is current.

## Positioning

The agent reads the law itself (3,132 documents, 71,879 articles from vbpl.vn), checks validity and amendment links, and its citations are verified mechanically: invented source ids are removed and flagged. Its tools are open to other agents over MCP.

## Operating Context

Visitors arrive from the portfolio or a shared link, often on a phone. The server sleeps when idle, so a first visit waits about 30 s. Each question takes 5 to 25 s while the agent searches; questions are limited per visitor per hour and per day. The interface is in Vietnamese.

## Capabilities and Constraints

- Ask: agent answer with source ids, sources with validity status, the agent's steps, latency, tokens.
- Look up: article search without the LLM, optionally within one document; optional reranking, slow on CPU.
- Evaluation report and architecture with MCP instructions.
- Questions are sent to OpenAI; visitors must not enter personal data. Answers are reference only, not legal advice.
- Validity statuses come from the source snapshot and may lag behind real changes.

## Brand Commitments

None beyond the name "Trợ lý pháp luật Việt Nam". The owner asked for a design that is beautiful and serious, fitting its subject (Vietnamese law).

## Evidence on Hand

Real benchmark results in `eval/REPORT.md` and `eval/results/`; a real answer screenshot in `docs/img/demo.png`. No user testimonials, usage numbers or endorsements exist; none may be shown.

## Product Principles

1. Every claim leads to an article a reader can open.
2. Show validity before the reader has to ask.
3. Make the agent's work visible, not hidden behind a spinner.
4. Sober and precise over persuasive: this is the law.

## Accessibility & Inclusion

WCAG 2.2 AA. Vietnamese diacritics must render correctly in every font used. Usable on a 320 px phone.

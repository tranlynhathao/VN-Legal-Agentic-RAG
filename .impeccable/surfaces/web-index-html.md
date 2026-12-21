---
version: 1
slug: "web-index-html"
primary_target: "web/index.html"
related_targets: []
---

Scope: the web demo of the Vietnamese legal assistant (web/index.html, web/app.css, web/app.js, served by app.py). Mode: Operate.

Audience and job: people in Vietnam asking a legal question who want an answer they can check against the article; recruiters and engineers who want to see what the agent did. Both weighted equally. Task: ask, watch the agent work, read the answer, open each cited article and see whether it is in force; look up articles without the LLM; read the evaluation and MCP instructions.

Constraints: Vietnamese UI with diacritics; WCAG 2.2 AA; 320 px phones; first visit can wait ~30 s for a cold server; per-visitor quota messages; no personal data; reference only, not legal advice.

## Direction contract

THESIS: Each question is received, processed and returned like a dossier at a one-stop service counter: the visitor sees every stage the agent passes through and receives the result with its legal grounds attached. Refuses the category default of a centred chat bubble column with a sources drawer.

OWN-WORLD: White form paper, deep form-blue header band and printed hairline rules, navy-black ink, numbered fields, tabular figures for every number and document code; red stamp reserved for validity states (partly repealed, flags); blue stamp for in force. Be Vietnam Pro, one family. Hairline seams, no shadows. Source cards in one size, rank by weight and caps.

STORY: The visitor understands that answers come only from cited articles, believes it because each [S] opens the article with its validity, and asks a second question.

FIRST VIEWPORT: Form-blue header band with name, English subtitle, corpus facts and tabs. Left 7/12: "Phiếu tiếp nhận câu hỏi" with numbered field 1 (question) and sample questions, then the receipts of the conversation. Right 5/12: "Tiến trình xử lý" four stages (Tiếp nhận, Tra cứu, Đối chiếu hiệu lực, Trả kết quả) lighting up live, metrics, then "Căn cứ pháp lý" cards. Primary action "Gửi câu hỏi" under the field.

FORM: assigned candidate 7 of 7 (one-stop receipt). Raises: ticket wallet (nothing disappears, it cancels: amended or repealed status stays visible with the amending documents), developer console (hairline seams, tabular figures), timetable rack (one size in source cards). Seed key a06c15b5.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance

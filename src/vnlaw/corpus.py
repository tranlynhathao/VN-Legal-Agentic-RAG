"""Turn vbpl.vn HTML into article-level records.

A record is one *Điều* (article) of one document, with its place in the document
(part, chapter, section) and the document's metadata. Long articles are split
into chunks at clause boundaries for retrieval; every chunk keeps a header with
the document and article so it can be understood on its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field

from selectolax.lexbor import LexborHTMLParser as HTMLParser

ARTICLE_RE = re.compile(r"^Điều\s+(\d+[a-zđ]?)\s*[.:]?\s*(.*)$", re.IGNORECASE)
HEADING_CLASSES = ("prov-part", "prov-chapter", "prov-section", "prov-subsection")
STOP_MARKERS = ("Nơi nhận:", "Nơi nhận :")
WS_RE = re.compile(r"[ \t\u00a0]+")

# Vietnamese type names used to build short display names ("Luật 45/2019/QH14").
LIVE_STATUSES = ("Còn hiệu lực", "Hết hiệu lực một phần", "Chưa có hiệu lực")


@dataclass
class Article:
    doc_id: str
    ordinal: int  # position of the article inside the document, unique per doc
    number: str  # "1", "12a" … as printed
    title: str  # article heading without "Điều N."
    text: str  # body: clauses and items, one per line
    path: list[str] = field(default_factory=list)  # part / chapter / section headings

    @property
    def uid(self) -> str:
        return f"{self.doc_id}#{self.ordinal}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["uid"] = self.uid
        return d


def _clean(text: str) -> str:
    text = WS_RE.sub(" ", text.replace("\r", ""))
    lines = [ln.strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln)


def _cut_tail(text: str) -> str:
    for marker in STOP_MARKERS:
        i = text.find(marker)
        if i != -1:
            text = text[:i]
    return text.rstrip()


def _blocks(html: str) -> Iterator[tuple[str, str]]:
    """Yield (prov-class or '', text) for every block-level paragraph in order."""
    tree = HTMLParser(html)
    body = tree.body
    if body is None:
        return
    for node in body.traverse(include_text=False):
        if node.tag == "div":
            # older pages put each paragraph in its own <div>: take leaf divs only
            if any(d.mem_id != node.mem_id for d in node.css("div, p, table")) or _inside_table(node):
                continue
        elif node.tag not in ("p", "table", "h1", "h2", "h3", "h4"):
            continue
        # a <p> inside a table is emitted once, as part of the table
        elif node.tag == "p" and _inside_table(node):
            continue
        cls = node.attributes.get("class") or ""
        prov = next((c for c in cls.split() if c.startswith("prov-")), "")
        if node.tag == "table":
            rows = []
            for tr in node.css("tr"):
                cells = [_clean(td.text(separator=" ")) for td in tr.css("td,th")]
                cells = [c for c in cells if c]
                if cells:
                    rows.append(" | ".join(cells))
            text = "\n".join(rows)
            prov = prov or "table"
        else:
            text = _clean(node.text(separator=" "))
        if text:
            yield prov, text


def _inside_table(node) -> bool:
    parent = node.parent
    while parent is not None:
        if parent.tag == "table":
            return True
        parent = parent.parent
    return False


def parse_articles(doc_id: str, html: str) -> list[Article]:
    blocks = list(_blocks(html))
    if any(cls == "prov-article" for cls, _ in blocks):
        articles = _parse_marked(doc_id, blocks)
    else:
        articles = _parse_unmarked(doc_id, blocks)
    return _drop_empty_repeats(articles)


def _drop_empty_repeats(articles: list[Article]) -> list[Article]:
    """Some pages end with a table of contents that repeats every heading with no body."""
    with_text = {a.number for a in articles if a.text}
    kept = [a for a in articles if a.text or a.number not in with_text]
    for i, a in enumerate(kept):
        a.ordinal = i
    return kept


def _parse_marked(doc_id: str, blocks: list[tuple[str, str]]) -> list[Article]:
    articles: list[Article] = []
    path: dict[str, str] = {}
    current: Article | None = None
    body: list[str] = []
    last_heading_cls = ""

    def flush() -> None:
        nonlocal current, body
        if current is not None:
            current.text = _cut_tail("\n".join(body))
            articles.append(current)
        current, body = None, []

    for cls, text in blocks:
        if cls in HEADING_CLASSES:
            flush()
            level = HEADING_CLASSES.index(cls)
            # "Chương I" followed by "NHỮNG QUY ĐỊNH CHUNG" share one class: join them
            if last_heading_cls == cls and cls in path:
                path[cls] = f"{path[cls]} {text}"
            else:
                path[cls] = text
                for deeper in HEADING_CLASSES[level + 1 :]:
                    path.pop(deeper, None)
            last_heading_cls = cls
            continue
        last_heading_cls = ""
        if cls == "prov-article":
            m = ARTICLE_RE.match(text)
            if m is None and current is not None:
                # some pages tag the article's first sentence as prov-article too
                body.append(text)
                continue
            flush()
            number, title = (m.group(1), m.group(2)) if m else ("", text)
            current = Article(
                doc_id=doc_id,
                ordinal=len(articles),
                number=number,
                title=title.strip(),
                text="",
                path=[" ".join(path[c].split()) for c in HEADING_CLASSES if c in path],
            )
            continue
        if current is not None:
            if text.startswith(STOP_MARKERS):
                flush()
                continue
            body.append(text)
    flush()
    return [a for a in articles if a.text or a.title]


def _parse_unmarked(doc_id: str, blocks: list[tuple[str, str]]) -> list[Article]:
    """Older pages without prov-* classes: split on lines that start with 'Điều N'."""
    lines: list[str] = []
    for _, text in blocks:
        lines.extend(text.split("\n"))
    articles: list[Article] = []
    chapter = ""
    expect_chapter_title = False
    current: Article | None = None
    body: list[str] = []
    for line in lines:
        if re.match(r"^(Chương|CHƯƠNG|Phần|PHẦN)\s+[IVXLC\d]+\s*$", line) or re.match(
            r"^(Chương|CHƯƠNG)\s+[IVXLC\d]+[.:]?\s", line
        ):
            if current is not None:
                current.text = _cut_tail("\n".join(body))
                articles.append(current)
                current, body = None, []
            chapter = line
            expect_chapter_title = True
            continue
        if current is None and chapter and expect_chapter_title and line.isupper():
            chapter = f"{chapter} {line}"
            expect_chapter_title = False
            continue
        expect_chapter_title = False
        m = ARTICLE_RE.match(line)
        if m and len(line) < 400:
            if current is not None:
                current.text = _cut_tail("\n".join(body))
                articles.append(current)
            current = Article(doc_id, len(articles), m.group(1), m.group(2).strip(), "", [chapter] if chapter else [])
            body = []
            continue
        if current is not None:
            if line.startswith(STOP_MARKERS):
                current.text = _cut_tail("\n".join(body))
                articles.append(current)
                current, body = None, []
                continue
            body.append(line)
    if current is not None:
        current.text = _cut_tail("\n".join(body))
        articles.append(current)
    return [a for a in articles if a.text or a.title]


def short_name(meta: dict) -> str:
    """'Bộ luật Lao động 45/2019/QH14' style name used in citations."""
    title = meta.get("title") or ""
    number = meta.get("so_ky_hieu") or ""
    # titles look like "Bộ luật Lao động số 45/2019/QH14" or "Nghị định số 168/2024/NĐ-CP Quy định …"
    head = re.split(r"\s+số\s+", title, maxsplit=1)[0].strip()
    kind = meta.get("loai_van_ban") or ""
    if kind in ("Nghị định", "Pháp lệnh", "Nghị quyết", "Thông tư") or not head or head == kind:
        return f"{kind} {number}".strip()
    if not head.lower().startswith(kind.lower()):
        head = f"{kind} {head}"
    head = kind + head[len(kind) :]  # "Bộ Luật lao động" -> "Bộ luật lao động"
    return f"{head} {number}".strip() if number and number != "Không số" else head


def chunk_article(article: Article, doc_name: str, max_chars: int = 1800) -> list[dict]:
    """Split an article into retrieval chunks at clause boundaries.

    Every chunk starts with a header naming the document and the article, so a
    chunk read alone still says where it comes from.
    """
    header = f"{doc_name} – Điều {article.number}. {article.title}".strip()
    lines = article.text.split("\n") if article.text else []
    pieces: list[list[str]] = [[]]
    size = 0
    for line in lines:
        starts_clause = bool(re.match(r"^(\d+[a-zđ]?\.|[a-zđ]\))\s", line))
        if pieces[-1] and size + len(line) > max_chars and (starts_clause or size > max_chars * 1.2):
            pieces.append([])
            size = 0
        # one line longer than the budget is split hard on sentence ends
        while len(line) > max_chars * 1.5:
            cut = line.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            pieces[-1].append(line[:cut])
            pieces.append([])
            line = line[cut:].lstrip()
        pieces[-1].append(line)
        size += len(line) + 1
    chunks = []
    for i, piece in enumerate(p for p in pieces if p or not lines):
        body = "\n".join(piece)
        chunks.append(
            {
                "chunk_id": f"{article.uid}/{i}",
                "uid": article.uid,
                "part": i,
                "text": f"{header}\n{body}".strip(),
            }
        )
    return chunks


def parse_text(doc_id: str, text: str) -> list[Article]:
    """Plain-text documents (one paragraph per line), as in the legacy crawl."""
    blocks = [("", ln.strip()) for ln in text.replace("\r", "").split("\n") if ln.strip()]
    return _drop_empty_repeats(_parse_unmarked(doc_id, blocks))

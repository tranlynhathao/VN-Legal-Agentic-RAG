"""Hybrid retrieval over the article corpus: BM25 + dense vectors, RRF fusion, cross-encoder rerank.

Everything is loaded from one index directory (see ``vnlaw.build_index``):
  docs.parquet, articles.parquet, chunks.parquet, relations.parquet
  emb.npy (float16, L2-normalised, one row per chunk), bm25/ (bm25s index)
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

EMBED_MODEL = "AITeamVN/Vietnamese_Embedding"
RERANK_MODEL = "AITeamVN/Vietnamese_Reranker"
RRF_K = 60

WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lower-cased syllables. Vietnamese words are space-separated syllables, so this
    is a fair BM25 unit without a word segmenter."""
    return WORD_RE.findall(unicodedata.normalize("NFC", text).lower())


def fold(text: str) -> str:
    """Lower-case and strip diacritics, for matching document names typed loosely."""
    text = unicodedata.normalize("NFD", text.lower()).replace("đ", "d")
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def rrf(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores


# a relation row reads "doc_id <label> other_doc_id"; these labels read it from the other end
INVERSE_LABELS = {
    "sửa đổi, bổ sung": "được sửa đổi, bổ sung bởi",
    "được sửa đổi bởi": "sửa đổi",
    "được bổ sung bởi": "bổ sung",
    "thay thế": "bị thay thế bởi",
    "bãi bỏ": "bị bãi bỏ (một phần) bởi",
    "làm hết hiệu lực": "bị làm hết hiệu lực bởi",
    "làm hết hiệu lực một phần": "bị làm hết hiệu lực một phần bởi",
    "bị làm hết hiệu lực bởi": "làm hết hiệu lực",
    "bị làm hết hiệu lực một phần bởi": "làm hết hiệu lực một phần",
    "quy định chi tiết": "được quy định chi tiết bởi",
    "được hướng dẫn bởi": "hướng dẫn",
    "hợp nhất": "được hợp nhất bởi",
}
RELATION_ORDER = {
    "bị thay thế bởi": 0,
    "bị làm hết hiệu lực bởi": 0,
    "bị làm hết hiệu lực một phần bởi": 1,
    "bị bãi bỏ (một phần) bởi": 1,
    "được sửa đổi, bổ sung bởi": 1,
    "được sửa đổi bởi": 1,
    "được bổ sung bởi": 1,
    "thay thế": 3,
    "sửa đổi, bổ sung": 3,
    "sửa đổi": 3,
    "bổ sung": 3,
    "bãi bỏ": 3,
    "làm hết hiệu lực": 3,
    "làm hết hiệu lực một phần": 3,
    "được hợp nhất bởi": 4,
    "hợp nhất": 4,
}


@dataclass
class Hit:
    uid: str
    doc_id: str
    doc_name: str
    number: str
    title: str
    status: str
    text: str  # full article text
    chunk_text: str  # best matching chunk
    score: float
    scores: dict = field(default_factory=dict)
    issued: str = ""
    matched: list[str] = field(default_factory=list)  # bodies of the article's matching chunks, best first

    @property
    def ref(self) -> str:
        return f"Điều {self.number} {self.doc_name}"

    def to_dict(self, max_chars: int | None = None) -> dict:
        text = self.text if max_chars is None or len(self.text) <= max_chars else self.text[:max_chars] + " …"
        return {
            "uid": self.uid,
            "doc_id": self.doc_id,
            "ref": self.ref,
            "document": self.doc_name,
            "article": self.number,
            "title": self.title,
            "status": self.status,
            "issued": self.issued,
            "text": text,
            "excerpt": clause_excerpts(self.text, self.matched[:1], 1500) if self.matched else "",
            "score": round(self.score, 4),
        }


class LegalIndex:
    def __init__(self, root: str | Path, device: str = "cpu", rerank: bool = True, mode: str | None = None):
        self.root = Path(root)
        self.device = device
        self.use_rerank = rerank
        # without a reranker, dense-only ranks better than RRF with BM25 (see eval/REPORT.md)
        self.mode = mode or ("hybrid" if rerank else "dense")
        self.docs = pd.read_parquet(self.root / "docs.parquet").set_index("id")
        self.articles = pd.read_parquet(self.root / "articles.parquet").set_index("uid")
        self.chunks = pd.read_parquet(self.root / "chunks.parquet")
        self.relations = pd.read_parquet(self.root / "relations.parquet")
        emb = np.load(self.root / "emb.npy")
        self.emb = emb.astype(np.float32)
        assert len(self.emb) == len(self.chunks), "embeddings and chunks are out of step"
        self.chunk_doc = self.chunks.doc_id.to_numpy()
        self.chunk_uid = self.chunks.uid.to_numpy()
        self._name_fold = {doc_id: fold(f"{r['name']} {r['title']} {r['so_ky_hieu']}") for doc_id, r in self.docs.iterrows()}
        self._short_fold = {doc_id: fold(r["name"]) for doc_id, r in self.docs.iterrows()}

    # -- models, loaded on first use -------------------------------------------------
    @cached_property
    def bm25(self):
        import bm25s

        return bm25s.BM25.load(str(self.root / "bm25"))

    @cached_property
    def embedder(self):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL, device=self.device)
        model.max_seq_length = 512
        return model

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder

        return CrossEncoder(RERANK_MODEL, device=self.device, max_length=512)

    def warm_up(self) -> None:
        _ = self.bm25, self.embedder
        if self.use_rerank:
            _ = self.reranker

    # -- lookup -----------------------------------------------------------------------
    def find_documents(self, name: str, limit: int = 5) -> list[str]:
        """Document ids whose name, title or number contains every word of ``name``."""
        q = fold(name)
        number = re.search(r"\d+/\d{4}/[\w\-đĐ]+", name)
        if number:
            exact = [i for i, r in self.docs.iterrows() if fold(r["so_ky_hieu"]) == fold(number.group(0))]
            if exact:
                return exact
        words = [w for w in re.findall(r"\w+", q) if w not in {"so", "nam"}]
        hits = [doc_id for doc_id, text in self._name_fold.items() if all(w in text for w in words)]
        # prefer a document whose own name starts with the words asked for ("Luật Đất đai" over
        # "Luật sửa đổi … Luật Đất đai"), then codes and laws over decrees, then the shortest name, then the newest
        rank = {"Hiến pháp": 0, "Bộ luật": 1, "Luật": 2, "Pháp lệnh": 3, "Nghị định": 4}
        phrase = " ".join(words)
        hits.sort(
            key=lambda i: (
                not self._short_fold[i].startswith(phrase),
                rank.get(self.docs.at[i, "loai_van_ban"], 9),
                len(self._short_fold[i]),
                -_year(self.docs.at[i, "ngay_ban_hanh"]),
            )
        )
        return hits[:limit]

    def article(self, uid: str) -> Hit:
        a = self.articles.loc[uid]
        d = self.docs.loc[a.doc_id]
        return Hit(
            uid,
            a.doc_id,
            d["name"],
            a.number,
            a.title,
            d["tinh_trang_hieu_luc"],
            a.text,
            "",
            1.0,
            issued=d["ngay_ban_hanh"] or "",
        )

    def get_article(self, document: str, number: str) -> list[Hit]:
        number = re.sub(r"(?i)^điều\s*", "", str(number)).strip().rstrip(".")
        out = []
        for doc_id in self.find_documents(document, limit=3):
            rows = self.articles[(self.articles.doc_id == doc_id) & (self.articles.number == number)]
            out += [self.article(uid) for uid in rows.index]
            if out:
                break
        return out

    def document_status(self, document: str) -> dict | None:
        ids = self.find_documents(document, limit=1)
        return self.status_of(ids[0]) if ids else None

    def changes_to(self, doc_id: str, limit: int = 3) -> list[dict]:
        """The documents that replaced, repealed or amended this one, newest first."""
        status = self.status_of(doc_id)
        if not status:
            return []
        return [r for r in status["related"] if RELATION_ORDER.get(r["relation"], 9) <= 1][:limit]

    def status_of(self, doc_id: str) -> dict | None:
        if doc_id not in self.docs.index:
            return None
        d = self.docs.loc[doc_id]
        rel = self.relations
        links = [
            {
                "relation": r.label,
                "document": r.title,
                "number": _text(r.so_ky_hieu),
                "status": _text(r.tinh_trang_hieu_luc),
                "issued": _text(r.ngay_ban_hanh),
            }
            for r in rel[rel.doc_id == doc_id].itertuples()
            if isinstance(r.title, str)
        ]
        if "src_title" in rel.columns:  # read the other documents' links backwards
            links += [
                {
                    "relation": INVERSE_LABELS.get(r.label, r.label),
                    "document": r.src_title,
                    "number": _text(r.src_so_ky_hieu),
                    "status": _text(r.src_tinh_trang_hieu_luc),
                    "issued": _text(r.src_ngay_ban_hanh),
                }
                for r in rel[rel.other_doc_id == doc_id].itertuples()
                if isinstance(r.src_title, str)
            ]
        seen, unique = set(), []
        for link in links:
            if (link["relation"], link["number"]) not in seen:
                seen.add((link["relation"], link["number"]))
                unique.append(link)
        # changes to this document first (what replaced or amended it), newest first; guidance documents last
        unique.sort(key=lambda x: (RELATION_ORDER.get(x["relation"], 9), -_year(x["issued"])))
        links = unique
        return {
            "document": d["name"],
            "title": _text(d["title"]),
            "number": _text(d["so_ky_hieu"]),
            "type": _text(d["loai_van_ban"]),
            "issued": _text(d["ngay_ban_hanh"]),
            "effective": _text(d["ngay_co_hieu_luc"]),
            "expired": _text(d["ngay_het_hieu_luc"]),
            "status": _text(d["tinh_trang_hieu_luc"]),
            "issuer": _text(d["co_quan_ban_hanh"]),
            "related": links[:25],
            "related_total": len(links),
        }

    # -- search -----------------------------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 6,
        documents: list[str] | None = None,
        candidates: int = 100,
        rerank_top: int = 12,
        rerank: bool | None = None,
        mode: str | None = None,
    ) -> tuple[list[Hit], dict]:
        """Return the top-k articles for ``query`` and a timing/trace dict.

        ``mode`` is "hybrid", "dense" or "bm25"; the index default depends on whether it reranks.
        """
        rerank = self.use_rerank if rerank is None else rerank
        mode = mode or ("hybrid" if rerank else self.mode)
        timing: dict[str, float] = {}
        mask = None
        if documents:
            mask = np.isin(self.chunk_doc, documents)

        bm: list[int] = []
        if mode in ("hybrid", "bm25"):
            t = time.perf_counter()
            bm_idx, bm_scores = self.bm25.retrieve(
                [tokenize(query)], k=min(len(self.chunks), candidates * (20 if mask is not None else 1)), show_progress=False
            )
            bm = [int(i) for i, s in zip(bm_idx[0], bm_scores[0]) if s > 0 and (mask is None or mask[i])][:candidates]
            timing["bm25_ms"] = _ms(t)

        dense: list[int] = []
        if mode in ("hybrid", "dense"):
            t = time.perf_counter()
            qv = self.embedder.encode([query], normalize_embeddings=True)[0].astype(np.float32)
            timing["embed_ms"] = _ms(t)
            t = time.perf_counter()
            sims = self.emb @ qv
            if mask is not None:
                sims = np.where(mask, sims, -1.0)
            top = np.argpartition(-sims, min(candidates, len(sims) - 1))[:candidates]
            dense = [int(i) for i in top[np.argsort(-sims[top])] if sims[i] > -1.0]
            timing["dense_ms"] = _ms(t)

        fused = rrf([bm, dense] if mode == "hybrid" else [bm] if mode == "bm25" else [dense])
        # collapse chunks to articles: an article keeps its best chunk score and its matching chunks
        best: dict[str, tuple[float, int]] = {}
        matched: dict[str, list[int]] = {}
        for idx, score in sorted(fused.items(), key=lambda kv: -kv[1]):
            uid = self.chunk_uid[idx]
            if uid not in best:
                best[uid] = (score, idx)
            matched.setdefault(uid, []).append(idx)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])

        hits = []
        for uid, (score, idx) in ranked[: max(k, rerank_top if rerank else k)]:
            h = self.article(uid)
            h.chunk_text = self.chunks.text.iat[idx]
            h.matched = [self.chunks.text.iat[i].split("\n", 1)[-1] for i in matched[uid][:3]]
            h.score = score
            h.scores = {"rrf": score}
            hits.append(h)

        if rerank and hits:
            t = time.perf_counter()
            # score the best-matching chunk: long articles (fines decrees) bury the relevant clause deep inside
            pairs = [(query, h.chunk_text) for h in hits]
            ce = self.reranker.predict(pairs, batch_size=16, show_progress_bar=False)
            for h, s in zip(hits, ce):
                h.scores["rerank"] = float(s)
                h.score = float(s)
            hits.sort(key=lambda h: -h.score)
            timing["rerank_ms"] = _ms(t)

        timing["total_ms"] = round(sum(timing.values()), 1)
        trace = {"query": query, "mode": mode, "rerank": rerank, "documents": documents, **timing}
        return hits[:k], trace


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


CLAUSE_START = re.compile(r"^\d+[a-zđ]?\.\s")


def clause_excerpts(text: str, bodies: list[str], limit: int) -> str:
    """Join matching chunks of a long article in reading order, each led by the start of its clause.

    Chunks split a long clause at its items, so a chunk can begin at "c) …" while the clause's lead-in,
    which carries the fine or the condition ("7. Phạt tiền từ 4.000.000 đồng … sau đây:"), sits in an
    earlier chunk. That line is put back in front.
    """
    lines = text.split("\n")
    starts, pos = [], 0
    for line in lines:
        starts.append(pos)
        pos += len(line) + 1
    parts = []
    for body in bodies:
        at = text.find(body[:200])
        if at < 0:
            parts.append((len(text), body))
            continue
        lead = ""
        if not CLAUSE_START.match(body):
            for line, start in zip(reversed(lines), reversed(starts)):
                if start < at and CLAUSE_START.match(line):
                    lead = line + "\n…\n"
                    break
        parts.append((at, lead + body))
    out, used = [], 0
    for _, part in sorted(parts):
        room = limit - used
        if room < min(300, len(part)):  # not enough left to be useful
            break
        out.append(part[:room])
        used += len(out[-1])
    return "\n…\n".join(out)


def _text(value) -> str | None:
    """Parquet gives NaN for a missing string; JSON wants null."""
    return value if isinstance(value, str) and value else None


def _year(date: str | None) -> int:
    m = re.search(r"(\d{4})", date if isinstance(date, str) else "")
    return int(m.group(1)) if m else 0


def load_stats(root: str | Path) -> dict:
    p = Path(root) / "corpus_stats.json"
    return json.loads(p.read_text()) if p.exists() else {}

"""Build the article corpus from the vbpl.vn dataset parquet files.

Usage: python -m vnlaw.build_corpus --raw RAW_DIR --out OUT_DIR

Reads metadata, content and relationships parquet files of
th1nhng0/vietnamese-legal-documents (CC BY 4.0) and writes:
  docs.parquet       one row per selected document
  articles.parquet   one row per article (Điều)
  chunks.parquet     retrieval chunks (long articles split at clause boundaries)
  relations.parquet  amend / replace / repeal / guide edges touching selected documents
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .corpus import LIVE_STATUSES, chunk_article, parse_articles, parse_text, short_name

KINDS = ("Hiến pháp", "Bộ luật", "Luật", "Pháp lệnh", "Nghị định")
# edges worth showing to a user who asks "is this still the current text?"
RELATION_LABELS = {
    "Sửa đổi, bổ sung": "sửa đổi, bổ sung",
    "Văn bản sửa đổi": "được sửa đổi bởi",
    "Văn bản bổ sung": "được bổ sung bởi",
    "Thay thế": "thay thế",
    "Bãi bỏ": "bãi bỏ",
    # on the page of document X: the documents that ended X (in whole or in part) …
    "Văn bản quy định hết hiệu lực": "bị làm hết hiệu lực bởi",
    "Văn bản quy định hết hiệu lực 1 phần": "bị làm hết hiệu lực một phần bởi",
    # … and the documents X itself ended
    "Văn bản hết hiệu lực": "làm hết hiệu lực",
    "Quy định chi tiết, hướng dẫn thi hành": "quy định chi tiết",
    "Văn bản HD, QĐ chi tiết": "được hướng dẫn bởi",
    "Hợp nhất": "hợp nhất",
}


def build_relations(rel: pd.DataFrame, meta: pd.DataFrame, have: set[str]) -> pd.DataFrame:
    """Relations touching a corpus document, with titles of both ends.

    A row reads "doc_id <label> other_doc_id"; retrieval also reads it backwards, so both ends carry a title.
    """
    rel = rel[rel.relationship.isin(RELATION_LABELS) & (rel.doc_id.isin(have) | rel.other_doc_id.isin(have))]
    titles = meta.set_index("id")[["title", "so_ky_hieu", "tinh_trang_hieu_luc", "ngay_ban_hanh"]]
    rel = rel.join(titles, on="other_doc_id")
    rel = rel.join(titles.add_prefix("src_"), on="doc_id")
    rel["label"] = rel.relationship.map(RELATION_LABELS)
    return rel.drop_duplicates(["doc_id", "other_doc_id", "label"]).reset_index(drop=True)


def select_docs(meta: pd.DataFrame) -> pd.DataFrame:
    sel = meta[meta.loai_van_ban.isin(KINDS) & meta.tinh_trang_hieu_luc.isin(LIVE_STATUSES)].copy()
    sel["name"] = [short_name(r) for r in sel.to_dict("records")]
    return sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-chars", type=int, default=1500)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_parquet(args.raw / "metadata.parquet")
    docs = select_docs(meta)
    ids = set(docs.id)
    content = pq.read_table(args.raw / "content.parquet", filters=[("id", "in", list(ids))]).to_pandas()
    names = dict(zip(docs.id, docs.name))

    articles, chunks, empty = [], [], []
    for doc_id, html in zip(content.id, content.content_html):
        arts = parse_articles(doc_id, html)
        if not arts:
            empty.append(doc_id)
            continue
        for a in arts:
            articles.append(a.to_dict())
            chunks.extend(chunk_article(a, names[doc_id], args.max_chars))

    # documents whose current HTML has no body: take the text from the older crawl of the same dataset
    supplemented = []
    legacy_meta_path, legacy_content_path = args.raw / "legacy_metadata.parquet", args.raw / "legacy_content.parquet"
    if empty and legacy_meta_path.exists() and legacy_content_path.exists():
        lm = pd.read_parquet(legacy_meta_path, columns=["id", "document_number", "effect_status"])
        want = docs[docs.id.isin(empty)][["id", "so_ky_hieu"]]
        pairs = want.merge(
            lm[lm.effect_status == "In effect"], left_on="so_ky_hieu", right_on="document_number", suffixes=("", "_legacy")
        )
        if len(pairs):
            lc = pq.read_table(legacy_content_path, filters=[("id", "in", pairs.id_legacy.tolist())]).to_pandas()
            text_by_id = dict(zip(lc.id, lc.content))
            for doc_id, legacy_id in zip(pairs.id, pairs.id_legacy):
                if doc_id in supplemented:
                    continue
                arts = parse_text(doc_id, text_by_id.get(legacy_id) or "")
                if not arts:
                    continue
                supplemented.append(doc_id)
                empty.remove(doc_id)
                for a in arts:
                    articles.append(a.to_dict())
                    chunks.extend(chunk_article(a, names[doc_id], args.max_chars))

    art_df = pd.DataFrame(articles)
    art_df["path"] = art_df["path"].map(json.dumps, na_action="ignore")
    chunk_df = pd.DataFrame(chunks)
    chunk_df["doc_id"] = chunk_df.uid.str.split("#").str[0]

    have = set(art_df.doc_id)
    docs = docs[docs.id.isin(have)]
    keep_cols = [
        "id",
        "name",
        "title",
        "so_ky_hieu",
        "loai_van_ban",
        "ngay_ban_hanh",
        "ngay_co_hieu_luc",
        "ngay_het_hieu_luc",
        "co_quan_ban_hanh",
        "linh_vuc",
        "tinh_trang_hieu_luc",
    ]
    docs[keep_cols].to_parquet(args.out / "docs.parquet", index=False)

    rel = build_relations(pd.read_parquet(args.raw / "relationships.parquet"), meta, have)
    rel.to_parquet(args.out / "relations.parquet", index=False)

    art_df.to_parquet(args.out / "articles.parquet", index=False)
    chunk_df.to_parquet(args.out / "chunks.parquet", index=False)

    lengths = chunk_df.text.str.len()
    stats = {
        "documents": int(len(docs)),
        "documents_without_articles": len(empty),
        "articles": int(len(art_df)),
        "chunks": int(len(chunk_df)),
        "chunk_chars_mean": int(lengths.mean()),
        "chunk_chars_p95": int(lengths.quantile(0.95)),
        "chunk_chars_max": int(lengths.max()),
        "by_kind": docs.loai_van_ban.value_counts().to_dict(),
        "relations": int(len(rel)),
        "documents_text_from_legacy_crawl": supplemented,
    }
    (args.out / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    (args.out / "empty_docs.txt").write_text("\n".join(empty))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

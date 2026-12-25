"""Write web/wall.json: every document of the index with its date, its number of articles, its validity, and which
documents changed it. The page draws the corpus from this file.

    python deploy/export_wall.py --index index
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

# "a <label> b": the first set says a changed b, the second that b changed a
CHANGES = {"sửa đổi, bổ sung", "thay thế", "bãi bỏ", "làm hết hiệu lực"}
CHANGED_BY = {"được sửa đổi bởi", "được bổ sung bởi", "bị làm hết hiệu lực bởi", "bị làm hết hiệu lực một phần bởi"}
STATUS = ["Còn hiệu lực", "Hết hiệu lực một phần", "Chưa có hiệu lực"]


def short(title: str, name: str) -> str:
    """The subject of a title such as "Nghị định số 12/2025/NĐ-CP quy định chi tiết ...", at most 110 characters."""
    number = name.split()[-1]
    text = re.sub(r"\s+", " ", title).strip()
    if number in text:
        text = text.split(number, 1)[1]
    text = re.sub(r"^[\s:.,–-]*(ngày \d+[/ ]\S+( năm \d+)?)?[\s:.,–-]*(của Chính phủ)?[\s:.,–-]*", "", text, flags=re.I)
    text = text or title
    text = text[0].upper() + text[1:]
    return text if len(text) <= 110 else text[:109].rsplit(" ", 1)[0] + "…"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--index", type=Path, required=True, help="folder with docs, articles and relations.parquet")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "web" / "wall.json")
    args = ap.parse_args()
    docs = pd.read_parquet(args.index / "docs.parquet")
    docs["n"] = docs["id"].map(pd.read_parquet(args.index / "articles.parquet", columns=["doc_id"]).groupby("doc_id").size())
    docs["day"] = pd.to_datetime(docs["ngay_ban_hanh"], format="%d/%m/%Y")
    docs = docs.sort_values(["day", "id"]).reset_index(drop=True)
    place = {i: k for k, i in enumerate(docs["id"])}
    rel = pd.read_parquet(args.index / "relations.parquet")
    rel = rel[rel.doc_id.isin(place) & rel.other_doc_id.isin(place)]
    by: dict[int, set[int]] = {}
    for a, label, b in zip(rel.doc_id, rel.label, rel.other_doc_id):
        old, new = (b, a) if label in CHANGES else (a, b) if label in CHANGED_BY else (None, None)
        if old and place[new] > place[old]:
            by.setdefault(place[old], set()).add(place[new])
    wall = {
        "id": docs["id"].tolist(),
        "name": docs["name"].tolist(),
        "title": [short(t, n) for t, n in zip(docs["title"], docs["name"])],
        "day": docs["day"].dt.strftime("%Y-%m-%d").tolist(),
        "articles": docs["n"].astype(int).tolist(),
        "status": [STATUS.index(s) for s in docs["tinh_trang_hieu_luc"]],
        "changed_by": {str(k): sorted(v) for k, v in sorted(by.items())},
    }
    args.out.write_text(json.dumps(wall, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{len(docs)} documents, {docs['n'].sum()} articles, {len(by)} changed by a later one -> {args.out}")


if __name__ == "__main__":
    main()

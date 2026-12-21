"""Assemble a search index directory from the corpus and the chunk embeddings.

Usage:
  python -m vnlaw.build_index --corpus CORPUS_DIR --emb EMB.npy --ids IDS.npy --emb-corpus OLD_CORPUS_DIR \
      --out INDEX_DIR [--device mps]

The embeddings come from the GPU job (jobs/kaggle_embed). A chunk reuses its GPU
embedding only when its id and text are unchanged since the corpus the job embedded
(--emb-corpus); every other chunk is embedded here with the same model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd

from .retrieval import EMBED_MODEL, tokenize

FILES = ("docs.parquet", "articles.parquet", "chunks.parquet", "relations.parquet", "corpus_stats.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--emb", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--emb-corpus", type=Path, help="corpus dir the embeddings were computed from (default: --corpus)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    chunks = pd.read_parquet(args.corpus / "chunks.parquet")
    old_chunks = pd.read_parquet((args.emb_corpus or args.corpus) / "chunks.parquet")
    ids = np.load(args.ids, allow_pickle=False)
    if len(ids) != len(old_chunks) or not (ids == old_chunks.chunk_id.to_numpy().astype(str)).all():
        raise SystemExit("embedding ids do not match the corpus they were computed from")
    old_emb = np.load(args.emb)
    if not np.allclose(np.linalg.norm(old_emb.astype(np.float32), axis=1), 1.0, atol=1e-2):
        raise SystemExit("embeddings are not L2-normalised")

    row_of = {(cid, text): i for i, (cid, text) in enumerate(zip(old_chunks.chunk_id, old_chunks.text))}
    rows = [row_of.get((cid, text), -1) for cid, text in zip(chunks.chunk_id, chunks.text)]
    emb = np.zeros((len(chunks), old_emb.shape[1]), dtype=np.float16)
    reuse = np.array([r >= 0 for r in rows])
    emb[reuse] = old_emb[[r for r in rows if r >= 0]]
    todo = np.flatnonzero(~reuse)
    if len(todo):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(EMBED_MODEL, device=args.device)
        model.max_seq_length = 512
        texts = chunks.text.iloc[todo].tolist()
        emb[todo] = model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True).astype(np.float16)
    print(f"reused {int(reuse.sum())} embeddings, computed {len(todo)}")

    for name in FILES:
        shutil.copy2(args.corpus / name, args.out / name)
    np.save(args.out / "emb.npy", emb.astype(np.float16))

    retriever = bm25s.BM25()
    retriever.index([tokenize(t) for t in chunks.text], show_progress=False)
    retriever.save(str(args.out / "bm25"))

    manifest = {
        "embedding_model": EMBED_MODEL,
        "chunks": int(len(chunks)),
        "embeddings_reused_from_gpu_job": int(reuse.sum()),
        "embeddings_computed_locally": int(len(todo)),
        "dim": int(emb.shape[1]),
        "source": "th1nhng0/vietnamese-legal-documents (CC BY 4.0), from vbpl.vn",
        "files": {p.name: sha256(p) for p in sorted(args.out.glob("*")) if p.is_file()},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

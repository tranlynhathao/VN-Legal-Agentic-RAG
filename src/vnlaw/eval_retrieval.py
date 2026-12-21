"""Retrieval evaluation on the Zalo AI 2021 Legal Text Retrieval test split (MTEB version).

Inputs come from the GPU job (jobs/kaggle_embed): document/query embeddings per
embedding model and cross-encoder scores for candidate pairs. BM25 and fusion run
here, so the numbers are reproducible on a laptop.

Usage: python -m vnlaw.eval_retrieval --job-out DIR --corpus-parquet ZALO_CORPUS --out eval/results/zalo.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd

from .retrieval import rrf, tokenize

KS = (1, 3, 5, 10)


def metrics(runs: dict[str, list[str]], qrels: dict[str, set[str]]) -> dict[str, float]:
    out = {f"recall@{k}": 0.0 for k in KS}
    out["mrr@10"] = 0.0
    out["ndcg@10"] = 0.0
    n = 0
    for qid, rel in qrels.items():
        ranked = runs.get(qid, [])
        n += 1
        for k in KS:
            out[f"recall@{k}"] += len(rel & set(ranked[:k])) / len(rel)
        for rank, d in enumerate(ranked[:10]):
            if d in rel:
                out["mrr@10"] += 1 / (rank + 1)
                break
        dcg = sum(1 / np.log2(r + 2) for r, d in enumerate(ranked[:10]) if d in rel)
        idcg = sum(1 / np.log2(r + 2) for r in range(min(len(rel), 10)))
        out["ndcg@10"] += dcg / idcg
    return {k: round(v / n, 4) for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-out", type=Path, required=True)
    ap.add_argument("--corpus-parquet", type=Path, required=True, help="Zalo corpus parquet (id,title,text)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rerank-top", type=int, default=20)
    ap.add_argument(
        "--fusion-depth", type=int, default=50, help="candidates per list fed to RRF (the rerank job scored this depth)"
    )
    ap.add_argument("--rerank-file", type=Path, help="cross-encoder scores (default: JOB_OUT/zl_rerank.parquet)")
    ap.add_argument("--rerank-timings", type=Path, help="timings.json of the rerank job")
    args = ap.parse_args()
    d = args.job_out

    docs = pd.read_parquet(args.corpus_parquet)
    doc_ids = pd.read_parquet(d / "zl_doc_ids.parquet").id.tolist()
    assert doc_ids == docs.id.tolist(), "corpus order differs from the GPU job"
    queries = pd.read_parquet(d / "zl_queries.parquet")
    qr = pd.read_parquet(d / "zl_qrels.parquet")
    qrels: dict[str, set[str]] = {}
    for r in qr.itertuples():
        if getattr(r, "score", 1) > 0:
            qrels.setdefault(str(r[1]), set()).add(str(r[2]))
    qids = queries.id.astype(str).tolist()
    qrels = {q: v for q, v in qrels.items() if q in set(qids)}

    full = (docs.title.fillna("") + "\n" + docs.text.fillna("")).str.strip().tolist()
    bm = bm25s.BM25()
    bm.index([tokenize(t) for t in full], show_progress=False)
    bm_idx, _ = bm.retrieve([tokenize(t) for t in queries.text], k=100, show_progress=False)

    runs_idx: dict[str, list[list[int]]] = {"BM25": [list(map(int, r)) for r in bm_idx]}
    for tag, label in (("bgem3", "Dense: BGE-M3"), ("aiteam", "Dense: Vietnamese_Embedding")):
        D = np.load(d / f"zl_{tag}_doc.npy").astype(np.float32)
        Q = np.load(d / f"zl_{tag}_q.npy").astype(np.float32)
        S = Q @ D.T
        top = np.argsort(-S, axis=1)[:, :100]
        runs_idx[label] = [list(map(int, r)) for r in top]

    hybrid = []
    for i in range(len(qids)):
        fused = rrf([runs_idx["BM25"][i][: args.fusion_depth], runs_idx["Dense: Vietnamese_Embedding"][i][: args.fusion_depth]])
        hybrid.append([j for j, _ in sorted(fused.items(), key=lambda kv: -kv[1])][:100])
    runs_idx["Hybrid (BM25 + dense, RRF)"] = hybrid

    ce = pd.read_parquet(args.rerank_file or d / "zl_rerank.parquet")
    ce_map = {(str(a), str(b)): s for a, b, s in zip(ce.query_id, ce.doc_id, ce.score)}
    reranked, missing = [], 0
    for i, q in enumerate(qids):
        head = hybrid[i][: args.rerank_top]
        scored = []
        for j in head:
            s = ce_map.get((q, str(doc_ids[j])))
            if s is None:
                missing += 1
                s = -1e9
            scored.append((s, j))
        reranked.append([j for _, j in sorted(scored, key=lambda x: -x[0])] + hybrid[i][args.rerank_top :])
    runs_idx[f"Hybrid + rerank top-{args.rerank_top}"] = reranked

    results = {}
    for name, ranks in runs_idx.items():
        runs = {q: [str(doc_ids[j]) for j in ranks[i]] for i, q in enumerate(qids)}
        results[name] = metrics(runs, qrels)
    timings = json.loads((d / "timings.json").read_text()) if (d / "timings.json").exists() else {}
    if args.rerank_timings and args.rerank_timings.exists():
        timings.update(json.loads(args.rerank_timings.read_text()))
    report = {
        "benchmark": "Zalo AI 2021 Legal Text Retrieval, MTEB test split (GreenNode/zalo-ai-legal-text-retrieval-vn)",
        "queries": len(qrels),
        "corpus": len(doc_ids),
        "rerank_pairs_missing": missing,
        "results": results,
        "gpu_timings_s": timings,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(pd.DataFrame(results).T.to_string())
    print("missing rerank pairs:", missing)


if __name__ == "__main__":
    main()

"""Retrieval evaluation on the product corpus with the hand-written question set.

eval/questions.tsv holds one question per article; the gold answer is that article.
Usage: python -m vnlaw.eval_corpus --index INDEX_DIR --out eval/results/corpus.json [--device mps]
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from .retrieval import LegalIndex

CONFIGS = {
    "BM25": {"mode": "bm25", "rerank": False},
    "Dense (Vietnamese_Embedding)": {"mode": "dense", "rerank": False},
    "Hybrid (RRF)": {"mode": "hybrid", "rerank": False},
    "Hybrid + rerank": {"mode": "hybrid", "rerank": True},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--questions", type=Path, default=Path("eval/questions.tsv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    qs = pd.read_csv(args.questions, sep="\t")
    index = LegalIndex(args.index, device=args.device, rerank=True)
    index.warm_up()
    index.search("khởi động", k=1)  # first call pays one-off costs

    results, per_question = {}, []
    for name, cfg in CONFIGS.items():
        ranks, lat = [], []
        for q in qs.itertuples():
            hits, trace = index.search(q.question, k=10, **cfg)
            uids = [h.uid for h in hits]
            rank = uids.index(q.gold_uid) + 1 if q.gold_uid in uids else None
            ranks.append(rank)
            lat.append(trace["total_ms"])
            per_question.append(
                {"config": name, "question": q.question, "gold": q.gold_uid, "rank": rank, "top1": uids[0] if uids else None}
            )
        r = np.array([x or 99 for x in ranks])
        results[name] = {
            "hit@1": round(float((r <= 1).mean()), 4),
            "hit@3": round(float((r <= 3).mean()), 4),
            "hit@5": round(float((r <= 5).mean()), 4),
            "hit@10": round(float((r <= 10).mean()), 4),
            "mrr@10": round(float(np.mean([1 / x if x <= 10 else 0 for x in r])), 4),
            "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        }
        print(name, results[name], flush=True)

    report = {
        "questions": len(qs),
        "corpus_articles": int(len(index.articles)),
        "corpus_chunks": int(len(index.chunks)),
        "hardware": f"{platform.machine()} {platform.system()}, device={args.device}",
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    pd.DataFrame(per_question).to_csv(args.out.with_suffix(".per_question.csv"), index=False)


if __name__ == "__main__":
    main()

"""GPU job: embed the legal corpus and score the Zalo Legal benchmark candidates.

Runs as a Kaggle kernel on 2x T4. Inputs: the chunk texts dataset (c1.parquet)
and the public Zalo Legal 2021 MTEB split from the Hugging Face Hub.
Outputs in /kaggle/working:
  c1_ids.npy, c1_emb.npy                corpus embeddings (float16, L2-normalised)
  zl_<model>_doc.npy, zl_<model>_q.npy  benchmark embeddings per embedding model
  zl_rerank.parquet                     reranker scores for candidate pairs
  timings.json
"""

import json
import os
import re
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bm25s==0.2.14"], check=True)

import bm25s  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

OUT = "/kaggle/working"
HF = "https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn/resolve/refs%2Fconvert%2Fparquet"
EMBEDDERS = {"aiteam": "AITeamVN/Vietnamese_Embedding", "bgem3": "BAAI/bge-m3"}
RERANKER = "AITeamVN/Vietnamese_Reranker"
timings = {}


def tok(text):
    return re.findall(r"\w+", text.lower())


def embed(model_id, texts, tag):
    """Encode on every visible GPU: one model copy per GPU, one thread each (CUDA releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor

    t = time.time()
    n = max(1, torch.cuda.device_count())
    models = []
    for i in range(n):
        m = SentenceTransformer(model_id, device=f"cuda:{i}")
        m.max_seq_length = 512
        m.half()
        models.append(m)
    # sort by length so batches pad little, then restore the order
    order = np.argsort([len(x) for x in texts])
    shards = np.array_split(order, n)

    def run(i):
        part = [texts[j] for j in shards[i]]
        return models[i].encode(part, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    with ThreadPoolExecutor(n) as ex:
        outs = list(ex.map(run, range(n)))
    emb = np.zeros((len(texts), outs[0].shape[1]), dtype=np.float16)
    for i in range(n):
        emb[shards[i]] = outs[i]
    del models
    torch.cuda.empty_cache()
    timings[tag] = round(time.time() - t, 1)
    print(tag, len(texts), timings[tag], "s", flush=True)
    return emb


src = [p for p in os.popen("find /kaggle/input -name c1.parquet").read().split() if p][0]
c1 = pd.read_parquet(src)
np.save(f"{OUT}/c1_ids.npy", c1.chunk_id.to_numpy().astype(str))
np.save(f"{OUT}/c1_emb.npy", embed(EMBEDDERS["aiteam"], c1.text.tolist(), "c1_aiteam"))
del c1

docs = pd.read_parquet(f"{HF}/corpus/test/0000.parquet")
queries = pd.read_parquet(f"{HF}/queries/test/0000.parquet")
qrels = pd.read_parquet(f"{HF}/qrels/test/0000.parquet")
docs["full"] = (docs.title.fillna("") + "\n" + docs.text.fillna("")).str.strip()
docs[["id"]].to_parquet(f"{OUT}/zl_doc_ids.parquet")
queries.to_parquet(f"{OUT}/zl_queries.parquet")
qrels.to_parquet(f"{OUT}/zl_qrels.parquet")

dense_top = {}
for tag, mid in EMBEDDERS.items():
    d = embed(mid, docs.full.tolist(), f"zl_{tag}_doc")
    q = embed(mid, queries.text.tolist(), f"zl_{tag}_q")
    np.save(f"{OUT}/zl_{tag}_doc.npy", d)
    np.save(f"{OUT}/zl_{tag}_q.npy", q)
    sims = torch.from_numpy(q).float().cuda() @ torch.from_numpy(d).float().cuda().T
    dense_top[tag] = sims.topk(50, dim=1).indices.cpu().numpy()

retriever = bm25s.BM25()
retriever.index([tok(t) for t in docs.full])
bm_idx, _ = retriever.retrieve([tok(t) for t in queries.text], k=50)

pairs = []
for qi in range(len(queries)):
    cand = set(bm_idx[qi].tolist()) | set(dense_top["aiteam"][qi].tolist()) | set(dense_top["bgem3"][qi][:20].tolist())
    pairs += [(qi, di) for di in sorted(cand)]
print("rerank pairs", len(pairs), flush=True)

t = time.time()
ce = CrossEncoder(RERANKER, device="cuda", max_length=1024)
ce.model.half()
scores = ce.predict(
    [(queries.text.iloc[qi], docs.full.iloc[di]) for qi, di in pairs], batch_size=64, show_progress_bar=False
)
timings["zl_rerank"] = round(time.time() - t, 1)
pd.DataFrame(
    {
        "query_id": [queries.id.iloc[qi] for qi, _ in pairs],
        "doc_id": [docs.id.iloc[di] for _, di in pairs],
        "score": np.asarray(scores, dtype=np.float32),
    }
).to_parquet(f"{OUT}/zl_rerank.parquet")
timings["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
json.dump(timings, open(f"{OUT}/timings.json", "w"), indent=1)
print(timings)

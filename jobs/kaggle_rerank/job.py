"""GPU job: score Zalo Legal candidate pairs with the Vietnamese cross-encoder.

Input: p2.parquet (query_id, doc_id, query, doc) built by the evaluation code.
Output: /kaggle/working/zl_rerank.parquet (query_id, doc_id, score) and timings.json.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder

src = [p for p in os.popen("find /kaggle/input -name p2.parquet").read().split() if p][0]
df = pd.read_parquet(src)
n = max(1, torch.cuda.device_count())
models = []
for i in range(n):
    m = CrossEncoder("AITeamVN/Vietnamese_Reranker", device=f"cuda:{i}", max_length=1024)
    m.model.half()
    models.append(m)
pairs = list(zip(df["query"], df["doc"]))
shards = np.array_split(np.arange(len(pairs)), n)
t = time.time()


def run(i):
    return models[i].predict([pairs[j] for j in shards[i]], batch_size=16, show_progress_bar=False)


with ThreadPoolExecutor(n) as ex:
    outs = list(ex.map(run, range(n)))
scores = np.zeros(len(pairs), dtype=np.float32)
for i in range(n):
    scores[shards[i]] = outs[i]
elapsed = round(time.time() - t, 1)
pd.DataFrame({"query_id": df.query_id, "doc_id": df.doc_id, "score": scores}).to_parquet("/kaggle/working/zl_rerank.parquet")
json.dump({"zl_rerank_s": elapsed, "pairs": len(pairs), "gpus": [torch.cuda.get_device_name(i) for i in range(n)]}, open("/kaggle/working/timings.json", "w"))
print("done", elapsed)

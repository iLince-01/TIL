# -*- coding: utf-8 -*-
"""Step 4 混合检索：向量（本地库） + 关键词（自实现 BM25） → RRF 融合 → 父块回填

为什么混合：向量漏专有名词/型号/编号，BM25 漏同义表达与换种说法。
为什么自己写 BM25：避免依赖 rank_bm25 + jieba，中文用「单字 + 二元组」分词就够用。
"""
import json
import math
import re
from collections import Counter

from config import CHUNKS_PATH, DOCSTORE_PATH, TOPK_VECTOR, TOPK_BM25, RRF_K, TOPK_FINAL
from common import embed_texts, trace
from vector_store import LocalVectorStore

_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(text):
    """中文：单字 + 相邻二元组（无需词典，召回稳定）；英文/数字：整词小写。"""
    text = text.lower()
    tokens = _WORD.findall(text)
    cjk = _CJK.findall(text)
    tokens += cjk
    tokens += [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
    return tokens


class BM25:
    """标准 BM25（k1=1.5, b=0.75），文档集合在内存里，万级 chunk 无压力。"""
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.docs = docs_tokens
        self.n = len(docs_tokens)
        self.avgdl = sum(len(d) for d in docs_tokens) / max(self.n, 1)
        self.tf = [Counter(d) for d in docs_tokens]
        df = Counter()
        for d in docs_tokens:
            for w in set(d):
                df[w] += 1
        self.idf = {w: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query_tokens):
        out = [0.0] * self.n
        for i in range(self.n):
            dl = len(self.docs[i])
            s = 0.0
            for w in query_tokens:
                f = self.tf[i].get(w)
                if not f:
                    continue
                idf = self.idf.get(w, 0.0)
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out[i] = s
        return out


_BM25_CACHE = None


def _load_bm25():
    global _BM25_CACHE
    if _BM25_CACHE is None:
        chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
        _BM25_CACHE = (BM25([tokenize(c["text"]) for c in chunks]), chunks)
    return _BM25_CACHE


def vector_search(query, k=TOPK_VECTOR):
    store = LocalVectorStore()
    if store.count() == 0:
        return []
    emb = embed_texts([query])[0]
    return [(cid, score) for cid, score, _m in store.search(emb, k)]


def bm25_search(query, k=TOPK_BM25):
    bm25, chunks = _load_bm25()
    scores = bm25.scores(tokenize(query))
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [(chunks[i]["chunk_id"], scores[i]) for i in ranked if scores[i] > 0]


def rrf_fuse(*hit_lists):
    """score = Σ 1/(RRF_K + rank)，多路结果按排名融合，不用调分数权重。"""
    fused = {}
    for hits in hit_lists:
        for rank, (cid, _s) in enumerate(hits, start=1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused, key=lambda c: -fused[c])


def retrieve(query):
    """返回最终 TopN 父块：[{parent_id, source, pages, text, child_hits}]"""
    vec = vector_search(query)
    kw = bm25_search(query)
    fused_ids = rrf_fuse(vec, kw)

    docstore = json.load(open(DOCSTORE_PATH, encoding="utf-8"))
    id2chunk = {c["chunk_id"]: c for c in
                (json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8"))}

    parents, seen = [], set()
    for cid in fused_ids:
        c = id2chunk.get(cid)
        if not c:
            continue
        pid = c["parent_id"]
        if pid in seen:
            continue
        seen.add(pid)
        parents.append({**docstore[pid], "parent_id": pid, "child_hits": [cid]})
        if len(parents) >= TOPK_FINAL:
            break

    trace("retrieve", query=query,
          vector=[i for i, _ in vec], bm25=[i for i, _ in kw],
          final=[p["parent_id"] for p in parents])
    return parents


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "测试问题"
    for p in retrieve(q):
        src = p["source"] + (f" p{min(p['pages'])}-{max(p['pages'])}" if p["pages"] else "")
        print(f"[{p['parent_id']}] {src}")
        print(p["text"][:200], "...\n")

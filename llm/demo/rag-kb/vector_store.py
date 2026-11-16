# -*- coding: utf-8 -*-
"""本地向量库（numpy 落盘）：替代 Chroma，零安装、够用、可替换。

设计取舍：
- 万级 chunk 以内，numpy 全量余弦相似度 <50ms，完全够用
- 向量在写入时做 L2 归一化，检索只需点积
- 元数据单独存 JSONL，与矩阵行序一一对应
- 换成 Chroma/FAISS 时，只替换本文件，step3/step4 不用动
"""
import json
import os

import numpy as np

from config import STORE_DIR

VEC_PATH = os.path.join(STORE_DIR, "vectors.npy")
META_PATH = os.path.join(STORE_DIR, "vectors_meta.jsonl")


def _normalize(m):
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class LocalVectorStore:
    def __init__(self):
        self.ids, self.metas, self.mat = [], [], None
        if os.path.exists(VEC_PATH) and os.path.exists(META_PATH):
            self.mat = np.load(VEC_PATH)
            self.metas = [json.loads(l) for l in open(META_PATH, encoding="utf-8")]
            self.ids = [m["chunk_id"] for m in self.metas]

    def count(self):
        return 0 if self.mat is None else len(self.ids)

    def reset(self):
        for p in (VEC_PATH, META_PATH):
            if os.path.exists(p):
                os.remove(p)
        self.ids, self.metas, self.mat = [], [], None

    def add(self, ids, embeddings, metas):
        """追加写入（重复 id 以先写入者为准，建库时幂等）。"""
        new_ids, new_embs, new_metas = [], [], []
        existed = set(self.ids)
        for cid, emb, meta in zip(ids, embeddings, metas):
            if cid in existed:
                continue
            new_ids.append(cid)
            new_embs.append(emb)
            new_metas.append(meta)
        if not new_ids:
            return 0

        m = _normalize(np.asarray(new_embs, dtype=np.float32))
        self.mat = m if self.mat is None else np.vstack([self.mat, m]).astype(np.float32)
        self.ids += new_ids
        self.metas += new_metas

        np.save(VEC_PATH, self.mat)
        with open(META_PATH, "a", encoding="utf-8") as f:
            for meta in new_metas:
                f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        return len(new_ids)

    def search(self, embedding, k=10):
        """余弦检索（向量已归一化 → 点积）。返回 [(chunk_id, score, meta)]。"""
        if self.mat is None or not len(self.ids):
            return []
        q = np.asarray(embedding, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scores = self.mat @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i]), self.metas[i]) for i in top]

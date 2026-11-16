# -*- coding: utf-8 -*-
"""Step 3 建索引：chunks.jsonl → 本地向量库（store/vectors.npy + vectors_meta.jsonl）

注意：换 embedding 模型必须 --rebuild 全量重建，不同模型的向量空间不通用。
"""
import json
import sys

from config import CHUNKS_PATH
from common import embed_texts, trace
from vector_store import LocalVectorStore

BATCH = 16  # 每批条数：CPU 上 bge/nomic 单批过大反而慢


def main(rebuild=False):
    store = LocalVectorStore()
    if rebuild:
        store.reset()
        print("已清空旧索引（换 embedding 模型后必须这么做）")

    chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
    if not chunks:
        print("没有子块，请先跑 step2_chunk.py")
        return 1

    total = 0
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        embs = embed_texts([c["text"] for c in batch])
        n = store.add(
            [c["chunk_id"] for c in batch],
            embs,
            [{"chunk_id": c["chunk_id"], "parent_id": c["parent_id"], "source": c["source"]}
             for c in batch],
        )
        total += n
        print(f"  向量化 {min(i + BATCH, len(chunks))}/{len(chunks)}（新增 {total}）")

    trace("index", count=total)
    print(f"\n索引完成：库存 {store.count()} 条子块向量")
    return 0


if __name__ == "__main__":
    sys.exit(main(rebuild="--rebuild" in sys.argv))

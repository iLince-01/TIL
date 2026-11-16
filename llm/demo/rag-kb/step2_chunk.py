# -*- coding: utf-8 -*-
"""Step 2 父子切分：docs.jsonl → chunks.jsonl

设计：
- 父块（parent，~PARENT_SIZE 字）：生成用，给 LLM 足够上下文，存 docstore
- 子块（child，~CHILD_SIZE 字）：检索用，小块命中更准
- 子块带 parent_id，检索命中的子块回填父块
- 切分只在句/段边界下刀（。！？；\n），不硬截断
"""
import json
import os
import re
import uuid

from config import STORE_DIR, CHUNKS_PATH, DOCSTORE_PATH, CHILD_SIZE, CHILD_OVERLAP, PARENT_SIZE
from common import trace

DOCS_PATH = os.path.join(STORE_DIR, "docs.jsonl")

_SENT_SPLIT = re.compile(r"(?<=[。！？；\n])")


def _split_by_boundary(text, size, overlap):
    """先按句边界切成句子，再组装到目标长度；带 overlap 防止语义被切断。"""
    sents = [s for s in _SENT_SPLIT.split(text) if s.strip()]
    chunks, buf = [], ""
    for s in sents:
        # 单句超长（极端表格行/代码行）：只能硬切，记 warn
        while len(s) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(s[:size])
            s = s[size - overlap:]
        if len(buf) + len(s) <= size:
            buf += s
        else:
            chunks.append(buf)
            # overlap：从上一块尾部借一部分
            buf = buf[-overlap:] + s if overlap > 0 else s
    if buf.strip():
        chunks.append(buf)
    return [c.strip() for c in chunks if c.strip()]


def build_parents(pages):
    """同文档的页/段按顺序合并成父块。pages: [{page, text}]"""
    parents, buf, buf_pages = [], "", []
    for p in pages:
        if buf and len(buf) + len(p["text"]) > PARENT_SIZE:
            parents.append({"text": buf, "pages": buf_pages})
            buf, buf_pages = "", []
        buf += ("\n" if buf else "") + p["text"]
        buf_pages.append(p["page"])
    if buf.strip():
        parents.append({"text": buf, "pages": buf_pages})
    return parents


def main():
    docs = [json.loads(l) for l in open(DOCS_PATH, encoding="utf-8")]
    # 按 source 分组，保持页序
    by_src = {}
    for r in docs:
        by_src.setdefault(r["source"], []).append(r)

    docstore, children = {}, []
    for source, units in by_src.items():
        parents = build_parents(units)
        for parent in parents:
            pid = uuid.uuid4().hex[:12]
            docstore[pid] = {
                "source": source,
                "pages": [p for p in parent["pages"] if p is not None],
                "text": parent["text"],
            }
            kids = _split_by_boundary(parent["text"], CHILD_SIZE, CHILD_OVERLAP)
            for i, k in enumerate(kids):
                children.append({
                    "chunk_id": f"{pid}-{i}",
                    "parent_id": pid,
                    "source": source,
                    "text": k,
                })

    os.makedirs(STORE_DIR, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in children:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(DOCSTORE_PATH, "w", encoding="utf-8") as f:
        json.dump(docstore, f, ensure_ascii=False, indent=1)

    trace("chunk", parents=len(docstore), children=len(children))
    sizes = [len(c["text"]) for c in children]
    print(f"父块 {len(docstore)} 个，子块 {len(children)} 个")
    print(f"子块长度 min/avg/max = {min(sizes)}/{sum(sizes)//len(sizes)}/{max(sizes)}")
    print(f"→ {CHUNKS_PATH}\n→ {DOCSTORE_PATH}")


if __name__ == "__main__":
    main()

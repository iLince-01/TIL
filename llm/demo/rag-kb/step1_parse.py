# -*- coding: utf-8 -*-
"""Step 1 文档解析与清洗：data/ 下所有文档 → store/docs.jsonl

支持：.pdf（逐页，带页码）、.md/.txt、.docx（装了 python-docx 才启用）。
输出记录：{doc_id, source, page, text}   page 为 null 表示整篇文档。
"""
import json
import os
import re
import sys
import uuid

from config import DATA_DIR, STORE_DIR
from common import trace

DOCS_PATH = os.path.join(STORE_DIR, "docs.jsonl")

# 解析阶段的清洗：切分之前做，晚了就污染 chunk
_NOISE = [
    (re.compile(r"\u0000"), ""),                     # NUL 乱码
    (re.compile(r"[ \t]+"), " "),                    # 连续空白
    (re.compile(r"\n{3,}"), "\n\n"),                 # 连续空行
    (re.compile(r"第\s*\d+\s*页\s*/?\s*共?\s*\d*\s*页?"), ""),  # 常见页脚水印
]


def clean_text(t):
    for pat, rep in _NOISE:
        t = pat.sub(rep, t)
    return t.strip()


def parse_pdf(path):
    import fitz  # PyMuPDF
    out = []
    doc = fitz.open(path)
    for i, page in enumerate(doc, start=1):
        t = page.get_text("text").strip()
        if t:  # 空白页直接丢弃
            out.append({"page": i, "text": clean_text(t)})
    doc.close()
    return out


def parse_plain(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return [{"page": None, "text": clean_text(f.read())}]


def parse_docx(path):
    try:
        import docx
    except ImportError:
        print(f"[skip] {path} 需要 python-docx（pip install python-docx）")
        return []
    d = docx.Document(path)
    paras = [p.text for p in d.paragraphs if p.text.strip()]
    # 注意：docx 没有页码，溯源粒度是段落序号；样式层级切分见 README「Word 文档」
    return [{"page": None, "text": clean_text("\n".join(paras))}]


PARSERS = {
    ".pdf": parse_pdf,
    ".md": parse_plain,
    ".txt": parse_plain,
    ".docx": parse_docx,
}


def main():
    if not os.path.isdir(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"已创建 {DATA_DIR}，请把文档放进去后重新运行本步骤")
        return

    records = []
    for root, _dirs, files in os.walk(DATA_DIR):
        for name in sorted(files):
            ext = os.path.splitext(name)[1].lower()
            fn = PARSERS.get(ext)
            if not fn:
                print(f"[skip] 不支持的格式：{name}")
                continue
            path = os.path.join(root, name)
            pages = fn(path)
            if not pages:
                print(f"[warn] 解析结果为空（可能是扫描件，需 OCR）：{name}")
                continue
            doc_id = uuid.uuid4().hex[:12]
            for p in pages:
                records.append({
                    "doc_id": doc_id,
                    "source": os.path.relpath(path, DATA_DIR),
                    "page": p["page"],
                    "text": p["text"],
                })
            print(f"[ok] {name}: {len(pages)} 页/段")

    with open(DOCS_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    trace("parse", files=len(set(r["source"] for r in records)), units=len(records))
    print(f"\n共 {len(records)} 条 → {DOCS_PATH}")


if __name__ == "__main__":
    sys.exit(main())

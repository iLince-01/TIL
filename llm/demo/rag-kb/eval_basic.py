# -*- coding: utf-8 -*-
"""轻量评测：recall@k。

评测集格式（eval/eval_set.jsonl，一行一题）：
{"question": "户外模式怎么切换？", "must_contain": ["状态位", "公共事件"]}

判定：检索回来的父块文本里出现 must_contain 任一关键词即算命中。
这是最粗糙的基线——先有数字，再谈优化。
"""
import json
import os
import sys

from step4_retrieve import retrieve
from config import BASE_DIR, TOPK_FINAL

EVAL_PATH = os.path.join(BASE_DIR, "eval", "eval_set.jsonl")


def main():
    if not os.path.exists(EVAL_PATH):
        os.makedirs(os.path.dirname(EVAL_PATH), exist_ok=True)
        with open(EVAL_PATH, "w", encoding="utf-8") as f:
            f.write('{"question": "示例问题：请换成你的真实问题", "must_contain": ["示例关键词"]}\n')
        print(f"已生成评测集模板 → {EVAL_PATH}\n请填入真实问题后重新运行")
        return

    cases = [json.loads(l) for l in open(EVAL_PATH, encoding="utf-8")]
    hit = 0
    for c in cases:
        parents = retrieve(c["question"])
        corpus = "\n".join(p["text"] for p in parents)
        ok = any(kw in corpus for kw in c["must_contain"])
        hit += ok
        mark = "✓" if ok else "✗"
        print(f"{mark} {c['question']}")
        if not ok:
            print(f"    期望关键词 {c['must_contain']} 未命中，检索到 {len(parents)} 个父块")

    n = len(cases)
    print(f"\nrecall@{TOPK_FINAL} = {hit}/{n} = {hit / n:.0%}")
    print("低于 80% 先改切分和检索，不要动 prompt。")


if __name__ == "__main__":
    sys.exit(main())

# -*- coding: utf-8 -*-
"""Step 5 对话式问答（REPL）：问题改写 → 检索 → 生成 → 引用溯源

三个底线写死在 QA prompt 里：
1. 只依据上下文，不臆造
2. 查不到就说查不到（显式兜底）
3. 回答标注来源与页码

记忆：只把 (question, answer) 存入最近 MEMORY_TURNS 轮，检索文档不入历史。
"""
import sys

from common import chat, trace
from step4_retrieve import retrieve
from config import MEMORY_TURNS

# ---------- Prompt 设计 ----------

CONDENSE_PROMPT = """你是一个问题改写器。根据对话历史，把用户的最新追问改写成一个\
不依赖上下文、可以独立理解的完整问题。可以适当补充关键词，但不要改变原意。
只输出改写后的问题本身，不要任何解释、引号或前后缀。

对话历史：
{history}

用户最新问题：{question}

改写后的独立问题："""

QA_PROMPT = """你是知识库问答助手。请只依据下面【检索到的资料】回答用户问题，\
不要使用资料之外的知识。

要求：
1. 只依据给出的资料回答，不要臆造；
2. 如果资料中没有答案，直接回答"未查到相关信息"，不要猜测；
3. 回答末尾用一行标注引用的来源，格式：来源：文件名 (第X-Y页)；资料中没有页码时只写文件名，不要编造页码。

【检索到的资料】
{context}

用户问题：{question}

回答："""


def build_context(parents):
    """把父块组装成带来源编号的资料区。"""
    parts = []
    for i, p in enumerate(parents, start=1):
        src = p["source"]
        if p["pages"]:
            src += f" (第{min(p['pages'])}-{max(p['pages'])}页)"
        parts.append(f"[资料{i}] 来源：{src}\n{p['text']}")
    return "\n\n".join(parts)


def format_history(history):
    return "\n".join(f"用户：{q}\n助手：{a}" for q, a in history) or "（无）"


def answer(question, history):
    # 1. 有历史就先改写（Condense Question），否则直接用原问题
    if history:
        rewritten = chat([{
            "role": "user",
            "content": CONDENSE_PROMPT.format(
                history=format_history(history), question=question),
        }])
        trace("rewrite", original=question, rewritten=rewritten)
        print(f"  [改写] {rewritten}")
        search_q = rewritten
    else:
        search_q = question

    # 2. 检索（混合召回 + RRF + 父块回填）
    parents = retrieve(search_q)
    if not parents:
        return "未查到相关信息。知识库为空或未命中，请确认文档已入库。", []

    # 3. 生成（QA 三底线）
    reply = chat([{
        "role": "user",
        "content": QA_PROMPT.format(context=build_context(parents), question=question),
    }])
    trace("answer", question=question, sources=[p["source"] for p in parents],
          answer=reply)
    return reply, parents


def repl():
    """命令行多轮问答。输入 q 退出，输入 /clear 清空记忆。"""
    print("RAG 问答（q 退出 / /clear 清空记忆）")
    history = []
    while True:
        try:
            q = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() == "q":
            break
        if q == "/clear":
            history = []
            print("记忆已清空")
            continue

        reply, parents = answer(q, history)
        print("\n" + reply)
        for p in parents:
            src = p["source"] + (f" p{min(p['pages'])}-{max(p['pages'])}" if p["pages"] else "")
            print(f"  · 命中 {p['parent_id']}  {src}")

        history.append((q, reply))
        history = history[-MEMORY_TURNS:]  # 只保留最近 k 轮


if __name__ == "__main__":
    if len(sys.argv) > 1:  # 单问模式：python step5_chat.py "问题"
        reply, _ = answer(sys.argv[1], [])
        print(reply)
    else:
        repl()

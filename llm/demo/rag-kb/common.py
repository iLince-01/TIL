# -*- coding: utf-8 -*-
"""公共工具：Ollama 客户端（stdlib urllib，零第三方依赖）+ 观测日志。

Langfuse 字段对齐：trace = 一次问答，每步记录输入/输出/耗时。
后续要接真 Langfuse，只需把 trace() 换成 SDK 的 span 上报。
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

from config import OLLAMA_URL, TRACE_PATH, STORE_DIR

os.makedirs(STORE_DIR, exist_ok=True)


def _post(path, payload, timeout):
    req = urllib.request.Request(
        OLLAMA_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ---------- Embedding ----------
def embed_texts(texts):
    """批量向量化。优先 /api/embed（批量），失败退回 /api/embeddings（单条）。"""
    from config import EMBED_MODEL
    try:
        data = _post("/api/embed", {"model": EMBED_MODEL, "input": texts}, 600)
        if data.get("embeddings"):
            return data["embeddings"]
    except (urllib.error.URLError, KeyError, ValueError):
        pass
    out = []
    for t in texts:
        data = _post("/api/embeddings", {"model": EMBED_MODEL, "prompt": t}, 120)
        out.append(data["embedding"])
    return out


# ---------- LLM ----------
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def chat(messages, timeout=300):
    """调用 Ollama /api/chat，自动剥离 qwen3 的 <think> 段。"""
    from config import LLM_MODEL
    data = _post("/api/chat",
                 {"model": LLM_MODEL, "messages": messages, "stream": False},
                 timeout)
    content = data["message"]["content"]
    return _THINK_RE.sub("", content).strip()


# ---------- 观测日志 ----------
def trace(step, **fields):
    """每一步追加一条 JSONL：{ts, step, ...fields}。最朴素但够用的可观测性。"""
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step}
    rec.update(fields)
    with open(TRACE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

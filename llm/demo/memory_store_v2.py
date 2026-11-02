# -*- coding: utf-8 -*-
"""
memory_store_v2.py —— 在 memory_store.py 之上加"记忆闸门"
==========================================================
原文件 memory_store.py 保持不变，本文件用**继承**扩展，只改三个行为：

1. 写入闸门（remember）
   反问 / 不确定 / 道歉式的回答不入库。
   事故现场：第一版把"你是用户，可以告诉我你的名字吗？"当知识存了下来，
   下次同问一句时它以 0.10 的距离排第一，把真正的答案（0.46）挤掉。
   一条垃圾记忆会永久污染同一个问题 —— 因为它按问题哈希 upsert，还会覆盖好答案。

2. 读取闸门（recall）
   存量脏数据不必手动清库，召回时直接丢弃低信息量条目。
   顺带多取几条候选，滤掉垃圾后仍能凑满 k 条。

3. 最近兜底（recent_clean）
   recent(1) 取到的那条也可能正是垃圾（它的 ts 反而更大），所以单独提供过滤版。

用法与 MemoryStore 完全一致：
    from memory_store_v2 import MemoryStore
    store = MemoryStore()
"""
from memory_store import MemoryStore as _BaseMemoryStore
from memory_store import OllamaEmbedding  # 复用，方便 from memory_store_v2 import *

__all__ = ["MemoryStore", "OllamaEmbedding", "is_low_value"]

# 助手"没给出实质信息"的信号：反问、不确定、道歉、查不到
# 注意：宁可漏记，不可错记 —— 漏记只是少一条参考，错记会反复复读。
LOW_VALUE_MARKERS = (
    "可以告诉我", "请告诉我", "能告诉我", "你叫什么", "您叫什么", "你叫啥",
    "我不知道", "不清楚", "不记得", "想不起来", "无法确定", "没法确定",
    "抱歉", "对不起", "暂时无法", "无法获取", "无法查询", "没有找到",
    "没有相关", "我不了解", "不太了解", "查不到",
)


def is_low_value(text: str) -> bool:
    """判断一段文本是否"没有信息量"。短于 2 字或命中反问/不确定信号即为低价值。"""
    t = (text or "").strip()
    if len(t) < 2:
        return True
    return any(m in t for m in LOW_VALUE_MARKERS)


def _answer_of(text: str) -> str:
    """从 "问：X\\n答：Y" 里取出 Y；格式不符就整段返回。"""
    if "答：" in text:
        return text.split("答：", 1)[1]
    return text


class MemoryStore(_BaseMemoryStore):
    """带读写闸门的记忆库。接口与 memory_store.MemoryStore 一致。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_filtered = 0      # 上次 recall 丢掉了多少条垃圾，供调用方打日志

    # ---------- 写：没信息的回答不留 ----------
    def remember(self, question: str, answer: str, session: str = "default") -> str:
        q, a = (question or "").strip(), (answer or "").strip()
        if not q or not a:
            return ""
        if is_low_value(a):
            return ""               # 闸门一：反问/不确定/道歉，不入库
        return super().remember(q, a, session)

    # ---------- 读：多取几条，滤掉垃圾再截断 ----------
    def recall(self, query: str, k: int = 3, max_distance: float = 0.85) -> list:
        if not (query or "").strip() or self.count() == 0:
            self.last_filtered = 0
            return []
        # 多取 k+3 条候选：过滤掉垃圾后才不至于凑不满 k
        hits = super().recall(query, k=k + 3, max_distance=max_distance)
        kept, filtered = [], 0
        for h in hits:
            if is_low_value(_answer_of(h["text"])):
                filtered += 1
                continue
            kept.append(h)
            if len(kept) >= k:
                break
        self.last_filtered = filtered
        return kept

    # ---------- 排查用：不过滤，原样返回 ----------
    def recall_all(self, query: str, k: int = 5, max_distance: float = 1.0) -> list:
        """/recall 调试用：不丢任何条目，能看清库里到底存了什么垃圾。"""
        self.last_filtered = 0
        return super().recall(query, k=k, max_distance=max_distance)

    # ---------- 最近兜底：同样要滤 ----------
    def recent_clean(self, limit: int = 5) -> list:
        """按时间倒序返回最近若干条**有价值**的记忆（跳过垃圾条目）。"""
        out = []
        for item in self.recent(limit + 5):
            if is_low_value(_answer_of(item["text"])):
                continue
            out.append(item)
            if len(out) >= limit:
                break
        return out

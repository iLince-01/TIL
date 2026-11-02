# -*- coding: utf-8 -*-
"""
memory_store_v3.py —— 在 v2 的读写闸门之上，再加"时效层"
=========================================================
原文件 memory_store.py / memory_store_v2.py 均未改动，本文件用继承扩展。

v2 解决了"垃圾进垃圾出"，但没解决"旧信息被当成现状"：
    你 11 月 1 日问"上海天气"，答"晴 20°C" 被写进长期记忆。
    11 月 5 日再问，它照样以高相似度召回，模型照抄四天前的天气。

v3 加三样东西：

1. 写入时打时效标签（ttl）
   命中天气/股价/实时/今天等词 → 6 小时或 1 天；
   其余（姓名、偏好、结论）→ 永久（ttl=0）。
   元数据里存 ttl 和 expires_at，不需要额外表。

2. 读取时丢掉过期条目
   过期的直接不进注入区 —— 与其给模型一个过期答案，不如让它重新调工具。
   用 last_expired 记录丢了几条，便于观察。

3. 每条记忆带"年龄"
   recall 返回的 hit 里多一个 age 字段（人类可读："3 天前"），
   调用方注入时可以写成 [3 天前]，配合 system prompt 里的"当前时间"，
   模型才有可能判断"这条已经过期了"。

额外提供 prune_expired()，把过期条目真正从库里删掉。

用法：
    from memory_store_v3 import MemoryStore
    store = MemoryStore()
    store.remember("上海天气", "晴 20°C")       # 自动识别为 6 小时时效
    store.remember("我叫 iLince", "记住了")      # 永久
"""
import time

from memory_store_v2 import MemoryStore as _V2MemoryStore
from memory_store_v2 import _answer_of, is_low_value

__all__ = [
    "MemoryStore", "is_low_value", "classify_ttl", "human_age", "ttl_text",
    "TTL_6H", "TTL_1D", "TTL_7D", "TTL_FOREVER",
]

TTL_6H = 6 * 3600
TTL_1D = 24 * 3600
TTL_7D = 7 * 24 * 3600
TTL_FOREVER = 0          # 0 = 永不过期

# 越靠前优先级越高。命中即返回对应 ttl。
# 只在"问 + 答"里找关键词，不叫模型判断 —— 这一步要够快、够便宜。
_TTL_RULES = (
    (("天气", "气温", "温度", "下雨", "下雪", "空气质量"), TTL_6H),
    (("股价", "汇率", "油价", "金价", "比特币", "实时", "现在几点", "当前"), TTL_6H),
    (("新闻", "最新", "今天", "今日", "明天", "今天下午", "今晚"), TTL_1D),
    (("本周", "这周", "这月", "最近趋势"), TTL_7D),
)


def classify_ttl(*texts: str) -> int:
    """按内容猜时效。返回秒数，0 表示永久。"""
    blob = " ".join(t for t in texts if t)
    for words, ttl in _TTL_RULES:
        if any(w in blob for w in words):
            return ttl
    return TTL_FOREVER


def human_age(ts) -> str:
    """把时间戳变成"3 天前"这种人类可读的年龄。"""
    if not ts:
        return "时间不详"
    delta = max(0, int(time.time()) - int(ts))
    if delta < 90:
        return "刚刚"
    if delta < 3600:
        return "%d 分钟前" % (delta // 60)
    if delta < 86400:
        return "%d 小时前" % (delta // 3600)
    if delta < 86400 * 30:
        return "%d 天前" % (delta // 86400)
    return "%d 个月前" % (delta // 86400 // 30)


def _is_expired(meta: dict, now: int = None) -> bool:
    """expires_at 为 0/缺失 = 永久有效（兼容 v1/v2 写入的旧数据）。"""
    exp = (meta or {}).get("expires_at") or 0
    return bool(exp) and exp < (now or int(time.time()))


def ttl_text(ttl: int) -> str:
    if not ttl:
        return "永久"
    if ttl < 3600:
        return "%d 分钟" % (ttl // 60)
    if ttl < 86400:
        return "%d 小时" % (ttl // 3600)
    return "%d 天" % (ttl // 86400)


class MemoryStore(_V2MemoryStore):
    """带时效的长期记忆。接口向后兼容，只是多一个 ttl 参数。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_expired = 0

    # ---------- 写：带 ttl ----------
    def remember(self, question: str, answer: str, session: str = "default",
                 ttl: int = None) -> str:
        q, a = (question or "").strip(), (answer or "").strip()
        if not q or not a:
            return ""
        if is_low_value(a):
            return ""                       # 闸门一：没信息量的回答不入库
        if ttl is None:
            ttl = classify_ttl(q, a)        # 没指定就按内容猜
        now = int(time.time())
        doc = "问：%s\n答：%s" % (q, a)
        self.col.upsert(
            ids=[self._mem_id(q)],
            documents=[doc],
            metadatas=[{
                "question": q,
                "answer": a[:2000],
                "session": session,
                "ts": now,
                "ttl": int(ttl or 0),
                "expires_at": now + int(ttl) if ttl else 0,
            }],
        )
        self.last_ttl = int(ttl or 0)       # 供调用方打日志
        return self._mem_id(q)

    # ---------- 读：滤垃圾 + 滤过期 ----------
    def recall(self, query: str, k: int = 3, max_distance: float = 0.85) -> list:
        if not (query or "").strip() or self.count() == 0:
            self.last_filtered = 0
            self.last_expired = 0
            return []
        # 一次 query 把 metadatas 一起拿回来，避免逐条回查
        # 多取 k+8：过期的、垃圾的都要先占位再筛掉
        raw = self.col.query(query_texts=[query], n_results=max(1, k + 8))
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        now = int(time.time())
        kept, filtered, expired = [], 0, 0
        for doc, meta, dist in zip(docs, metas, dists):
            meta = meta or {}
            if dist is not None and dist > max_distance:
                continue
            if is_low_value(_answer_of(doc)):
                filtered += 1
                continue
            if _is_expired(meta, now):
                expired += 1
                continue
            kept.append({
                "text": doc,
                "distance": round(float(dist), 4),
                "ts": meta.get("ts", 0),
                "question": meta.get("question", ""),
                "ttl": meta.get("ttl", 0),
                "expires_at": meta.get("expires_at", 0),
                "age": human_age(meta.get("ts", 0)),
            })
            if len(kept) >= k:
                break
        self.last_filtered = filtered
        self.last_expired = expired
        return kept

    # ---------- 最近兜底：滤垃圾 + 滤过期 ----------
    def recent(self, limit: int = 5) -> list:
        """覆盖 v1：多返回 question / ttl / expires_at，供过滤与注入使用。"""
        res = self.col.get(include=["documents", "metadatas"])
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        pairs = sorted(zip(docs, metas), key=lambda p: (p[1] or {}).get("ts", 0), reverse=True)
        out = []
        for d, m in pairs[:limit]:
            m = m or {}
            out.append({
                "text": d, "ts": m.get("ts", 0),
                "question": m.get("question", ""),
                "ttl": m.get("ttl", 0),
                "expires_at": m.get("expires_at", 0),
            })
        return out

    def recent_clean(self, limit: int = 5) -> list:
        now = int(time.time())
        out = []
        for item in self.recent(limit + 10):
            if is_low_value(_answer_of(item["text"])):
                continue
            if _is_expired(item, now):
                continue
            item["age"] = human_age(item.get("ts", 0))
            out.append(item)
            if len(out) >= limit:
                break
        return out

    # ---------- 维护 ----------
    def prune_expired(self) -> int:
        """把过期条目真正删掉，返回删除条数。"""
        res = self.col.get(include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        now = int(time.time())
        dead = [i for i, m in zip(ids, metas) if _is_expired(m, now)]
        if dead:
            self.col.delete(ids=dead)
        return len(dead)

    def stats(self) -> dict:
        base = super().stats()
        res = self.col.get(include=["metadatas"])
        metas = res.get("metadatas") or []
        now = int(time.time())
        base["expired"] = sum(1 for m in metas if _is_expired(m, now))
        base["timed"] = sum(1 for m in metas if (m or {}).get("ttl"))
        return base

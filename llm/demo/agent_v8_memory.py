# -*- coding: utf-8 -*-
"""
v8：多轮对话 Agent + 带时效的长期记忆
=====================================
基于 agent_v7_memory.py（原文件未改动），只补一件事：**记忆会过期**。

为什么需要
----------
v7 解决了"垃圾进垃圾出"，但记忆是永久有效的：
  11 月 1 日问"上海天气"，答"晴 20°C" 写进库；
  11 月 5 日再问，照样以高相似度召回，模型把四天前的天气当现状回答。
更阴的是记忆里存的"今天"、"明天"这类相对时间 —— 过一天就错位了。

v8 的三处改动
-------------
1. 记忆层换成 memory_store_v3.MemoryStore
   - 写入时按内容打 ttl：天气/行情 6 小时，新闻/今天 1 天，偏好/姓名永久
   - 读取时丢掉已过期条目（宁可让模型重查工具，也不给它过期答案）
2. 注入时每条带年龄：[3 分钟前] / [2 天前]，并在 system 里给出**当前时间**
   —— 没有"现在几点"，模型看见"3 天前"也没有参照
3. 规则里明确禁止把记忆里的"今天"直接套到今天

新增命令 /prune：把过期条目真正从库里删掉。

运行：
    python agent_v8_memory.py

命令：
    /new 重置对话 | /mem 记忆状态 | /recall X 检索（不过滤，看原始数据）
    /prune 清理过期 | /forget 清空 | /exit 退出

环境变量：
    AGENT_MODEL / NUM_CTX / MEM_TOP_K / MEM_MAX_CHARS / MEM_DISABLE / MEMORY_DIR
"""
import json
import os
from datetime import datetime

import ollama

MODEL = os.environ.get("AGENT_MODEL", "qwen3:8b")
MAX_ROUNDS = 5
MAX_HISTORY = 40
NUM_CTX = int(os.environ.get("NUM_CTX", "3072"))
MEM_TOP_K = int(os.environ.get("MEM_TOP_K", "3"))
MEM_MAX_CHARS = int(os.environ.get("MEM_MAX_CHARS", "140"))
MEM_DISABLE = os.environ.get("MEM_DISABLE") == "1"

SYSTEM_PROMPT = (
    "你是用户的本地私人助手，用中文简洁回答。"
    "天气、计算等事实信息必须通过工具获取，不要编造工具没有提供的数据。"
)

MEM_HEADER = "\n\n【长期记忆·关于这位用户的既有事实】\n"
MEM_FOOTER = (
    "\n使用规则：\n"
    "1. 记忆里已经明确给出的事实（姓名、偏好、地点、结论），直接采用，"
    "不要反问用户，不要说你不知道。\n"
    "2. 记忆与用户本轮说法冲突时，以本轮为准，并按新说法回答。\n"
    "3. 记忆与当前问题无关就忽略，不要凭空引用。\n"
    "4. 记忆里没有的信息，如实说没有，不要编造。\n"
    "5. 方括号里是这条记忆距今多久。天气、气温、行情、日程这类信息，"
    "超过 1 小时就不要当现状，需要时重新调用工具确认。\n"
    "6. 记忆里若写了“今天”“明天”“昨天”，那是**记录当时**的说法，"
    "要按上面给出的当前时间和记忆年龄往前推算，不要直接套到今天。\n"
)


# ---------- 工具 ----------
WMO_DESC = {
    0: "晴", 1: "基本晴", 2: "局部多云", 3: "阴",
    45: "雾", 48: "雾凇",
    51: "毛毛雨", 53: "毛毛雨", 55: "浓毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "阵雨", 81: "阵雨", 82: "强阵雨", 85: "阵雪", 86: "阵雪",
    95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "雷阵雨伴冰雹",
}


def _http_json(url: str, params: dict, timeout: int = 8) -> dict:
    from urllib.parse import urlencode
    from urllib.request import build_opener, ProxyHandler
    opener = build_opener(ProxyHandler({}))     # 绕过系统代理
    with opener.open(url + "?" + urlencode(params), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_weather(city: str) -> str:
    """用 Open-Meteo 查真实天气：免注册、免 key、零第三方依赖。"""
    try:
        results = _http_json(
            "https://geocoding-api.open-meteo.com/v1/search",
            {"name": city, "count": 1, "language": "zh", "format": "json"},
        ).get("results")
        if not results:
            return json.dumps({"error": f"找不到城市 {city}"}, ensure_ascii=False)
        loc = results[0]

        cw = _http_json(
            "https://api.open-meteo.com/v1/forecast",
            {"latitude": loc["latitude"], "longitude": loc["longitude"],
             "current_weather": "true", "timezone": "auto"},
        )["current_weather"]
        desc = WMO_DESC.get(cw.get("weathercode"), f"天气代码 {cw.get('weathercode')}")
        print(f"天气查询成功: {loc.get('name', city)} {desc} {cw['temperature']}°C")
        return json.dumps({"city": loc.get("name", city), "weather": desc,
                           "temp": f"{cw['temperature']}°C",
                           "wind": f"{cw['windspeed']}km/h",
                           "source": "open-meteo（真实数据）"}, ensure_ascii=False)
    except Exception as e:
        print(f"天气查询失败: {e}")
        return json.dumps({"error": f"天气查询失败: {e}"}, ensure_ascii=False)


def add(a: float, b: float) -> float:
    return a + b


TOOL_REGISTRY = {"get_weather": get_weather, "add": add}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询某个城市的当前天气和气温",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，如 上海"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "计算两个数字之和",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                "required": ["a", "b"],
            },
        },
    },
]


# ---------- 记忆层 ----------
def init_memory():
    if MEM_DISABLE:
        print("[记忆] 已通过 MEM_DISABLE=1 关闭")
        return None
    try:
        from memory_store_v3 import MemoryStore
        store = MemoryStore()
        s = store.stats()
        print("[记忆] 已就绪：%d 条（有时效 %d，已过期 %d）｜%s"
              % (s["count"], s["timed"], s["expired"], s["path"]))
        return store
    except Exception as e:
        print("[记忆] 不可用，本次以普通对话运行：%s" % e)
        return None


def build_system_prompt(store, question: str) -> str:
    """拼 system prompt：当前时间 + 检索到的记忆（带年龄）。"""
    head = SYSTEM_PROMPT + "\n\n当前时间：" + datetime.now().strftime("%Y-%m-%d %H:%M")
    if not store:
        return head
    try:
        hits = store.recall(question, k=MEM_TOP_K)
        # 时序问题（"我刚问了什么"）靠语义召回兜不住，补一条最近的有效记忆
        rec = store.recent_clean(1)
        if rec and all(rec[0]["text"] != h["text"] for h in hits):
            hits = hits + [{"text": rec[0]["text"], "age": rec[0].get("age", "刚刚")}]
        filtered = getattr(store, "last_filtered", 0)
        expired = getattr(store, "last_expired", 0)
    except Exception as e:
        print("[记忆] 检索失败（忽略）：%s" % e)
        return head
    if not hits:
        notes = []
        if filtered:
            notes.append("垃圾 %d" % filtered)
        if expired:
            notes.append("过期 %d" % expired)
        print("[记忆] 无可用记忆" + ("（滤掉 %s）" % "，".join(notes) if notes else ""))
        return head

    lines = []
    for i, h in enumerate(hits, 1):
        text = h["text"].replace("\n", " ")
        if len(text) > MEM_MAX_CHARS:
            text = text[:MEM_MAX_CHARS] + "…"
        lines.append("%d. [%s] %s" % (i, h.get("age") or "时间不详", text))

    notes = []
    if filtered:
        notes.append("垃圾 %d" % filtered)
    if expired:
        notes.append("过期 %d" % expired)
    print("[记忆] 命中 %d 条（%s）%s"
          % (len(hits), "/".join(h.get("age", "?") for h in hits),
             "，滤掉 " + "，".join(notes) if notes else ""))
    return head + MEM_HEADER + "\n".join(lines) + "\n" + MEM_FOOTER


def save_memory(store, question: str, answer: str) -> None:
    if not store or not answer or len(question.strip()) < 4:
        return
    if "出错了" in answer or "达到工具调用轮数上限" in answer:
        return          # 失败的回答不值得记住
    try:
        mid = store.remember(question, answer)
        if not mid:
            print("[记忆] 本轮回答无实质信息，未写入")
        else:
            from memory_store_v3 import ttl_text
            ttl = getattr(store, "last_ttl", 0)
            if ttl:
                print("[记忆] 已写入（时效 %s）" % ttl_text(ttl))
    except Exception as e:
        print("[记忆] 写入失败（忽略）：%s" % e)


# ---------- 核心循环 ----------
def chat_once(messages: list, question: str, store=None) -> str:
    """追加问题 → 跑工具循环 → 写回记忆。历史保留在 messages 里。"""
    messages[0]["content"] = build_system_prompt(store, question)
    messages.append({"role": "user", "content": question})

    for round_no in range(1, MAX_ROUNDS + 1):
        resp = ollama.chat(model=MODEL, messages=messages, tools=TOOL_SPECS,
                           think=False, options={"num_ctx": NUM_CTX})
        msg = resp["message"]
        messages.append(msg)

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            answer = msg["content"]
            save_memory(store, question, answer)
            return answer

        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            print(f"  [round {round_no}] 调用工具 {name}({args})")
            try:
                result = TOOL_REGISTRY[name](**args)
            except Exception as e:
                print(f"工具执行出错: {e}")
                result = f"工具执行出错: {e}"
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            messages.append({"role": "tool", "content": content})

    return "达到工具调用轮数上限，停止。"


def trim_history(messages: list) -> list:
    """超长时从 user 边界切，保证 tool 与 tool_calls 配对不被拆开。"""
    if len(messages) - 1 <= MAX_HISTORY:
        return messages
    rest = messages[1:][-MAX_HISTORY:]
    for i, m in enumerate(rest):
        if m.get("role") == "user":
            return [messages[0]] + rest[i:]
    return messages


# ---------- 交互入口 ----------
def repl():
    store = init_memory()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"多轮对话已就绪（模型 {MODEL}，num_ctx={NUM_CTX}）。/help 查看命令。")

    while True:
        try:
            q = input("\n你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/exit", "/quit", "exit", "quit"):
            break
        if q in ("/new", "/reset"):
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("(当前对话已重置；长期记忆保留)")
            continue
        if q == "/help":
            print("命令：/new 重置 | /mem 状态 | /recall 关键词 | /prune 清理过期 | /forget 清空 | /exit")
            continue
        if q == "/mem":
            if not store:
                print("(记忆未启用)")
            else:
                s = store.stats()
                print("记忆 %d 条（有时效 %d，已过期 %d）｜模型 %s｜目录 %s"
                      % (s["count"], s["timed"], s["expired"], s["embed_model"], s["path"]))
            continue
        if q == "/prune":
            if not store:
                print("(记忆未启用)")
                continue
            n = store.prune_expired()
            print("(已清理 %d 条过期记忆，剩余 %d 条)" % (n, store.count()))
            continue
        if q.startswith("/recall"):
            if not store:
                print("(记忆未启用)")
                continue
            kw = q[len("/recall"):].strip()
            if not kw:
                print("用法：/recall 上海天气")
                continue
            # 故意不过滤：手动排查时要能看见脏数据和过期条目
            recall_fn = getattr(store, "recall_all", store.recall)
            hits = recall_fn(kw, k=5, max_distance=1.0)
            if not hits:
                print("(没有相关记忆)")
            for i, h in enumerate(hits, 1):
                print("  %d. [%.2f] %s" % (i, h["distance"], h["text"].replace("\n", " ")[:120]))
            continue
        if q == "/forget":
            if not store:
                print("(记忆未启用)")
                continue
            print("将清空 %d 条长期记忆，输入 yes 确认：" % store.count())
            if input("> ").strip().lower() == "yes":
                store.clear()
                print("(已清空)")
            else:
                print("(已取消)")
            continue

        try:
            answer = chat_once(messages, q, store)
        except Exception as e:
            answer = f"出错了: {e}（模型或 Ollama 服务不可用？）"
        print(f"\n助手> {answer}")
        messages = trim_history(messages)


def agent(question: str) -> str:
    """一次性问答（兼容旧调用），记忆仍会写入/读取。"""
    store = init_memory()
    return chat_once([{"role": "system", "content": SYSTEM_PROMPT}], question, store)


if __name__ == "__main__":
    repl()

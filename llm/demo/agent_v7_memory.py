# -*- coding: utf-8 -*-
"""
v7：多轮对话 Agent + 长期记忆（带读写闸门）
============================================
基于 agent_v6_memory.py（原文件未改动），修的是"记忆自我污染"：

v6 的 bug
---------
第一轮问"我叫什么名字"，模型答不出，反问"可以告诉我你的名字吗？"。
这句话被 save_memory 当正常回答存进了向量库（只过滤了"出错了"）。
第二轮同问一句，问题文本几乎一字不差 → 这条垃圾记忆余弦距离 0.10 排第一，
真名那条 0.46 排第二 → 模型照着 system prompt 里的第 1 条复读了一遍。
错误的答案一旦入库，就会在每次相似提问时被优先召回，永远无法自我纠正。

v7 的四处改动
-------------
1. 记忆层换成 memory_store_v2.MemoryStore：写入时过滤反问/不确定/道歉式回答，
   读取时也过滤存量垃圾（老库里那条脏数据不用手动删）
2. MEM_HEADER 改为硬指令："记忆已给出的事实直接采用，不要反问用户"
3. 最近兜底改用 recent_clean()，避免兜底又捞回一条垃圾
4. 日志显示被滤掉的条数，方便观察闸门是否在工作

运行前提：
    ollama pull qwen3:8b
    ollama pull nomic-embed-text
运行：
    python agent_v7_memory.py

命令：
    /new      重置当前对话（不动长期记忆）
    /mem      查看记忆库状态
    /recall X 手动检索（不过滤，能看到脏数据长什么样）
    /forget   清空长期记忆（需要输入 yes 确认）
    /exit     退出

环境变量：
    AGENT_MODEL   聊天模型，默认 qwen3:8b
    NUM_CTX       上下文窗口，默认 3072
    MEM_TOP_K     每轮注入的记忆条数，默认 3
    MEM_MAX_CHARS 单条记忆注入的最大字数，默认 140
    MEM_DISABLE   设为 1 则关闭记忆
    MEMORY_DIR    向量库目录，默认 ./memory_db
"""
import json
import os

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

# 关键改动：从"仅供参考"改成"给出事实就直接用"
MEM_HEADER = "\n\n【长期记忆·关于这位用户的既有事实】\n"
MEM_FOOTER = (
    "\n使用规则：\n"
    "1. 记忆里已经明确给出的事实（姓名、偏好、地点、结论），直接采用，"
    "不要反问用户，不要说你不知道。\n"
    "2. 记忆与用户本轮说法冲突时，以本轮为准，并按新说法回答。\n"
    "3. 记忆与当前问题无关就忽略，不要凭空引用。\n"
    "4. 记忆里没有的信息，如实说没有，不要编造。\n"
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
        from memory_store_v2 import MemoryStore
        store = MemoryStore()
        print("[记忆] 已就绪：%d 条记忆（%s）" % (store.count(), store.path))
        return store
    except Exception as e:
        print("[记忆] 不可用，本次以普通对话运行：%s" % e)
        return None


def build_system_prompt(store, question: str) -> str:
    """把检索到的记忆拼进 system prompt；没有记忆就用原始提示词。"""
    if not store:
        return SYSTEM_PROMPT
    try:
        hits = store.recall(question, k=MEM_TOP_K)
        # 语义检索答不了"最近问过什么"这类时序问题，补一条最近记忆兜底。
        # 用 recent_clean：v6 的 recent(1) 会正好捞回那条垃圾。
        rec = store.recent_clean(1)
        if rec and all(rec[0]["text"] != h["text"] for h in hits):
            hits = hits + [{"text": rec[0]["text"], "distance": None}]
        filtered = getattr(store, "last_filtered", 0)
    except Exception as e:
        print("[记忆] 检索失败（忽略）：%s" % e)
        return SYSTEM_PROMPT
    if not hits:
        if filtered:
            print("[记忆] 无可用记忆（滤掉 %d 条低信息量）" % filtered)
        else:
            print("[记忆] 无可用记忆")
        return SYSTEM_PROMPT

    lines = []
    for i, h in enumerate(hits, 1):
        text = h["text"].replace("\n", " ")
        if len(text) > MEM_MAX_CHARS:
            text = text[:MEM_MAX_CHARS] + "…"
        tag = "（最近）" if h.get("distance") is None else ""
        lines.append("%d. %s%s" % (i, text, tag))
    shown = ["%.2f" % h["distance"] for h in hits if h.get("distance") is not None]
    extra = "，滤掉 %d 条垃圾" % filtered if filtered else ""
    print("[记忆] 命中 %d 条（距离 %s）%s" % (len(hits), "/".join(shown) or "-", extra))
    return SYSTEM_PROMPT + MEM_HEADER + "\n".join(lines) + MEM_FOOTER


def save_memory(store, question: str, answer: str) -> None:
    if not store or not answer or len(question.strip()) < 4:
        return
    if "出错了" in answer or "达到工具调用轮数上限" in answer:
        return          # 失败的回答不值得记住
    try:
        mid = store.remember(question, answer)
        if not mid:
            print("[记忆] 本轮回答无实质信息，未写入")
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
            print("命令：/new 重置对话 | /mem 记忆状态 | /recall 关键词 | /forget 清空记忆 | /exit 退出")
            continue
        if q == "/mem":
            if not store:
                print("(记忆未启用)")
            else:
                s = store.stats()
                print("记忆 %d 条 | 模型 %s | 目录 %s" % (s["count"], s["embed_model"], s["path"]))
            continue
        if q.startswith("/recall"):
            if not store:
                print("(记忆未启用)")
                continue
            kw = q[len("/recall"):].strip()
            if not kw:
                print("用法：/recall 上海天气")
                continue
            # 这里故意不过滤：手动排查时要能看见脏数据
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

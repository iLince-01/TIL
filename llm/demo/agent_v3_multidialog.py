# -*- coding: utf-8 -*-
"""
带 tool call 的多轮对话 Agent（无框架，纯 Ollama）
=================================================
运行前提：
    ollama pull qwen3:8b      # 工具调用 本地8b
    pip install ollama
运行：
    python agent_v3_multidialog.py

多轮对话：
    直接连续提问即可，模型记得之前说过什么（如"上海"）。
    /new   重置对话
    /exit  退出

真实天气：
    走 Open-Meteo，免注册、免 key、零第三方依赖（标准库 urllib）。
    （OpenWeather 在当前网络下超时不可达，已弃用。）
"""
import json
import os

import ollama

# MODEL = os.environ.get("AGENT_MODEL", "qwen2.5:7b")
MODEL = os.environ.get("AGENT_MODEL", "qwen3:8b")
MAX_ROUNDS = 5      # 单个问题内，最多允许模型连续调工具的轮数
MAX_HISTORY = 40    # 对话历史最多保留的消息条数（不含 system），防止上下文无限膨胀


SYSTEM_PROMPT = (
    "你是用户的本地私人助手，用中文简洁回答。"
    "天气、计算等事实信息必须通过工具获取，不要编造工具没有提供的数据。"
)

# ---------- 第 1 步：定义工具（就是普通 Python 函数） ----------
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
    """标准库 HTTP GET -> JSON，不依赖 requests。"""
    from urllib.parse import urlencode
    from urllib.request import urlopen
    with urlopen(url + "?" + urlencode(params), timeout=timeout) as r:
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


# 函数名 -> 实际函数 的注册表，模型只给名字，你负责找到并执行
TOOL_REGISTRY = {
    "get_weather": get_weather,
    "add": add,
}

# ---------- 第 2 步：给模型写"工具说明书"（JSON Schema） ----------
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


# ---------- 第 3 步：单轮问答（在已有历史上继续，核心循环） ----------
def chat_once(messages: list, question: str) -> str:
    """把用户问题追加到 messages，跑完工具循环，返回最终答案。
    历史留在 messages 里，实现多轮记忆。"""
    messages.append({"role": "user", "content": question})

    for round_no in range(1, MAX_ROUNDS + 1):
        # resp = ollama.chat(model=MODEL, messages=messages, tools=TOOL_SPECS)
        # think模式会很慢
        resp = ollama.chat(model=MODEL, messages=messages, tools=TOOL_SPECS, think=False)
        msg = resp["message"]
        messages.append(msg)  # 模型的回复（可能含 tool_calls）必须放回历史

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            return msg["content"]  # 模型信息够了，直接给出最终答案

        # 模型说要调工具 -> 你执行 -> 结果作为 tool 消息回传
        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]  # 已是 dict
            print(f"  [round {round_no}] 调用工具 {name}({args})")
            try:
                result = TOOL_REGISTRY[name](**args)
            except Exception as e:
                print(f"chat：工具执行出错: {e}")
                result = f"工具执行出错: {e}"  # 把错误喂回模型，让它自己调整
            # 已是字符串就直接用，避免重复 json.dumps 造成双重转义
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            messages.append({"role": "tool", "content": content})

    return "达到工具调用轮数上限，停止。"


# ---------- 第 4 步：历史裁剪，防止上下文无限膨胀 ----------
def trim_history(messages: list) -> list:
    """超过 MAX_HISTORY 时丢最旧的消息, 保留最近 40 条消息。
    裁剪点必须落在 user 消息上，保证 tool 消息不会失去前面对应的 assistant(tool_calls)。"""
    if len(messages) - 1 <= MAX_HISTORY:  # -1 是 system
        return messages
    rest = messages[1:][-MAX_HISTORY:]
    for i, m in enumerate(rest):
        if m.get("role") == "user":
            return [messages[0]] + rest[i:]
    return messages


# ---------- 第 5 步：多轮对话入口 ----------
def repl():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"多轮对话已就绪（模型 {MODEL}）。/new 重置，/exit 退出。")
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
            print("(对话已重置)")
            continue
        if q == "/help":
            print("命令：/new 重置对话 | /exit 退出")
            continue

        try:
            answer = chat_once(messages, q)
        except Exception as e:
            answer = f"出错了: {e}（模型或 Ollama 服务不可用？）"
        print(f"\n助手> {answer}")
        messages = trim_history(messages)


# 兼容旧接口（agent_selftest.py 还在用它）：一次性问答
def agent(question: str) -> str:
    return chat_once([{"role": "system", "content": SYSTEM_PROMPT}], question)


if __name__ == "__main__":
    repl()

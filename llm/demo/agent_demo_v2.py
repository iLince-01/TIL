# -*- coding: utf-8 -*-
"""
带 tool call 的单轮 Agent（v2 稳定版）
=====================================
相比 agent_demo.py 修了三个问题：
  1. 代理穿透：httpx 默认读 HTTP_PROXY，连 127.0.0.1:11434 也走代理转发，
     而非流式请求在生成期间不发任何字节，代理空闲约 30s 就掐断连接
     -> 用 trust_env=False + NO_PROXY 让 Ollama 走直连
  2. 长生成被中断：改用 stream=True，持续有字节流动，同时能看到逐字输出
  3. 偶发断连无兜底：加 2 次自动重试（仅对网络类异常，业务错误不重试）

运行前提：
    ollama pull qwen2.5:7b
    pip install ollama
运行：
    python agent_demo_v2.py
换模型：
    set AGENT_MODEL=qwen3:8b
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

# —— 必须在 import ollama 之前设置：让 httpx 不要把本机请求送到代理 ——
os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

import httpx  # noqa: E402
import ollama  # noqa: E402

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("AGENT_MODEL", "qwen2.5:7b")
MAX_ROUNDS = 5   # 单轮问题内，最多允许模型连续调工具的轮数
MAX_RETRY = 2    # 网络类异常的重试次数

# trust_env=False：不读 HTTP_PROXY/HTTPS_PROXY 等环境变量；timeout=None：CPU 推理慢也不超时
client = ollama.Client(host=OLLAMA_HOST, trust_env=False, timeout=None)

SYSTEM_PROMPT = (
    "你是用户的本地私人助手，用中文简洁回答。"
    "天气、计算等事实信息必须通过工具获取，不要编造工具没有提供的数据。"
)

# Open-Meteo 的 WMO 天气代码 -> 中文
WMO_DESC = {
    0: "晴", 1: "晴间多云", 2: "局部多云", 3: "阴",
    45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "大阵雪",
    95: "雷阵雨", 96: "雷阵雨伴小冰雹", 99: "雷阵雨伴大冰雹",
}


# ---------- 第 1 步：定义工具（就是普通 Python 函数） ----------
def get_weather(city: str) -> str:
    """真实天气：Open-Meteo，免 key，只用标准库 urllib（无需 requests）。"""
    try:
        name = urllib.parse.quote(city)
        url = ("https://geocoding-api.open-meteo.com/v1/search"
               "?name=" + name + "&count=1&language=zh&format=json")
        with urllib.request.urlopen(url, timeout=8) as r:
            geo = json.loads(r.read().decode("utf-8"))
        results = geo.get("results")
        if not results:
            return json.dumps({"error": "找不到城市 " + city}, ensure_ascii=False)
        loc = results[0]

        url = ("https://api.open-meteo.com/v1/forecast?latitude=" + str(loc["latitude"])
               + "&longitude=" + str(loc["longitude"]) + "&current_weather=true&timezone=auto")
        with urllib.request.urlopen(url, timeout=8) as r:
            w = json.loads(r.read().decode("utf-8"))
        cw = w["current_weather"]
        code = cw.get("weathercode")
        return json.dumps({
            "city": loc.get("name", city),
            "weather": WMO_DESC.get(code, "天气代码 " + str(code)),
            "temp": str(cw["temperature"]) + "°C",
            "wind": str(cw["windspeed"]) + "km/h",
            "source": "open-meteo（真实数据）",
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": "天气查询失败: " + str(e)}, ensure_ascii=False)


def add(a: float, b: float) -> float:
    return a + b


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


# ---------- 第 3 步：流式调用（边生成边收，避免代理空闲掐断） ----------
def chat_stream(messages):
    kwargs = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOL_SPECS,
        "stream": True,
        "keep_alive": "30m",   # 30 分钟内不卸载模型，避免反复加载
    }
    if MODEL.startswith("qwen3"):
        kwargs["think"] = False   # qwen3 关思考模式，CPU 上才不会先"自言自语"半分钟

    stream = client.chat(**kwargs)
    content_parts = []
    tool_calls = []
    for chunk in stream:
        msg = chunk.get("message") or {}
        piece = msg.get("content") or ""
        if piece:
            content_parts.append(piece)
            print(piece, end="", flush=True)
        for call in (msg.get("tool_calls") or []):
            if call not in tool_calls:   # 防止分片重复累加
                tool_calls.append(call)
    print()

    message = {"role": "assistant", "content": "".join(content_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def chat_with_retry(messages):
    """只对网络类异常重试；模型返回的业务错误不重试，避免重复执行工具。"""
    for attempt in range(MAX_RETRY + 1):
        try:
            return chat_stream(messages)
        except (httpx.TransportError, ConnectionError, TimeoutError) as e:
            if attempt >= MAX_RETRY:
                raise
            wait = 2 * (attempt + 1)
            print("\n[连接中断] %s: %s -> %d 秒后重试（%d/%d）"
                  % (type(e).__name__, e, wait, attempt + 1, MAX_RETRY))
            time.sleep(wait)
        except Exception as e:
            # Ollama 返回 4xx/5xx 时不重试，直接暴露原因
            raise RuntimeError("Ollama 调用失败: %s" % e)


# ---------- 第 4 步：Agent 主循环 ----------
def chat_once(messages, question):
    messages.append({"role": "user", "content": question})

    for round_no in range(1, MAX_ROUNDS + 1):
        msg = chat_with_retry(messages)
        messages.append(msg)   # 模型回复（可能含 tool_calls）必须放回历史

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            return msg["content"]   # 模型信息够了，直接给最终答案

        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]   # 已是 dict
            print("  [round %d] 调用工具 %s(%s)" % (round_no, name, args))
            try:
                result = TOOL_REGISTRY[name](**args)
            except KeyError:
                result = "工具不存在: " + name   # 模型编了工具名，如实告诉它
            except Exception as e:
                result = "工具执行出错: %s" % e     # 错误也喂回模型，让它自己调整
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            messages.append({"role": "tool", "content": content})

    return "达到工具调用轮数上限，停止。"


def agent(question):
    return chat_once([{"role": "system", "content": SYSTEM_PROMPT}], question)


if __name__ == "__main__":
    proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    if proxy:
        print("[提示] 检测到系统代理 %s，Ollama 走直连（少一层转发）" % proxy)
    print("[模型] %s @ %s" % (MODEL, OLLAMA_HOST))

    question = "今天天气怎么样，12+92是多少"
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])

    try:
        answer = agent(question)
        print("\n[最终回答] " + answer)
    except KeyboardInterrupt:
        # Ctrl+C 时给个明确提示，而不是甩一坨 traceback
        print("\n[已取消] 手动中断。CPU 推理本来就慢，看进度可以等流式输出，"
              "或用 3B 模型：set AGENT_MODEL=qwen2.5:3b")
        sys.exit(130)
    except Exception as e:
        print("\n[出错] %s" % e)

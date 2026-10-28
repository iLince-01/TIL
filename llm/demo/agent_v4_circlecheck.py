# -*- coding: utf-8 -*-
"""
Agent tool_call + 多轮对话 + 历史裁剪 + 循环检测
================================================================
在多轮对话版基础上新增/合并的机制：

  1. 循环检测：相同工具+相同参数连续出现 2 次，
     在工具结果后追加提示，逼模型基于已有信息收敛
  2. 强制收口：达到 MAX_ROUNDS 时不报"上限停止"退出，
     而是去掉 tools 再调一次，模型只能用已有信息作答
  3. trim_history：沿用 agent_v3_multidialog.py 的实现（只切 user 边界）
  4. 网络稳定三件套（来自 v2/v3 排查结论）：
     - trust_env=False + NO_PROXY：Ollama 直连不过代理
     - stream=True：边生成边输出，长回答不再"静默 30 秒"
     - 网络类异常自动重试 2 次（业务错误不重试，避免工具重复执行）

运行：
    python agent_v4_circlecheck.py              # 交互模式（/new /help /exit）
    python agent_v4_circlecheck.py "12+92是多少" # 单次提问
换模型：
    set AGENT_MODEL=qwen2.5:7b
"""
import json
import os
import sys

# —— 必须在 import ollama 之前：本机 Ollama 走直连，不过代理 ——
os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"

import ollama  # noqa: E402  （必须晚于 NO_PROXY 设置，httpx 在 import 时读环境变量）

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.environ.get("AGENT_MODEL", "qwen3:8b")
MAX_ROUNDS = 5      # 单个问题内，最多几"批"工具调用（每批可含并行多个调用）
MAX_HISTORY = 40    # 对话历史最多保留的消息条数（不含 system）
MAX_RETRY = 2       # 网络类异常重试次数

# trust_env=False：不读 HTTP_PROXY；timeout=None：CPU 推理慢也不超时
client = ollama.Client(host=OLLAMA_HOST, trust_env=False, timeout=None)

SYSTEM_PROMPT = (
    "你是用户的本地私人助手，用中文简洁回答。"
    "天气、计算等事实信息必须通过工具获取，不要编造工具没有提供的数据。"
    "工具结果已足够回答时，直接给出最终答案，不要重复调用相同的工具。"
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
        return json.dumps({"city": loc.get("name", city), "weather": desc,
                           "temp": f"{cw['temperature']}°C",
                           "wind": f"{cw['windspeed']}km/h",
                           "source": "open-meteo（真实数据）"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"天气查询失败: {e}"}, ensure_ascii=False)


def add(a: float, b: float) -> float:
    return a + b


TOOL_REGISTRY = {
    "get_weather": get_weather,
    "add": add,
}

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


# ---------- 事件输出：控制台 / SSE 共用同一套核心 ----------
def console_emit(event: dict) -> None:
    """默认输出适配器：把核心层的事件打印到终端。"""
    t = event.get("type")
    if t == "token":
        print(event["text"], end="", flush=True)
    elif t == "tool":
        print("\n  [round %(round)d] 调用工具 %(text)s" % event, flush=True)
    elif t == "info":
        print("\n[%s]" % event["text"], flush=True)


# ---------- 底层调用：流式 + 重试 ----------
def chat_stream(messages: list, use_tools: bool = True, emit=console_emit) -> dict:
    kwargs = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "keep_alive": "30m",   # 30 分钟内不卸载模型，避免反复加载
    }
    if use_tools:
        kwargs["tools"] = TOOL_SPECS
    if MODEL.startswith("qwen3"):
        kwargs["think"] = False   # qwen3 关思考模式；非 qwen3 模型不传该参数

    stream = client.chat(**kwargs)
    content_parts, tool_calls = [], []
    for chunk in stream:
        msg = chunk.get("message") or {}
        piece = msg.get("content") or ""
        if piece:
            content_parts.append(piece)
            emit({"type": "token", "text": piece})
        for call in (msg.get("tool_calls") or []):
            if call not in tool_calls:   # 防止分片重复累加
                tool_calls.append(call)

    message = {"role": "assistant", "content": "".join(content_parts)}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def chat_with_retry(messages: list, use_tools: bool = True, emit=console_emit) -> dict:
    """只对网络类异常重试；业务错误不重试，避免工具被重复执行。"""
    import time
    for attempt in range(MAX_RETRY + 1):
        try:
            return chat_stream(messages, use_tools=use_tools, emit=emit)
        except (ConnectionError, TimeoutError) as e:
            if attempt >= MAX_RETRY:
                raise
            wait = 2 * (attempt + 1)
            emit({"type": "info", "text": f"连接中断 {e} -> {wait} 秒后重试（{attempt + 1}/{MAX_RETRY}）"})
            time.sleep(wait)
        except Exception as e:
            raise RuntimeError(f"Ollama 调用失败: {e}")


# ---------- 历史裁剪（沿用 multi_dailog 实现） ----------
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


# ---------- 工具执行 ----------
def call_tool(name: str, args: dict) -> str:
    try:
        result = TOOL_REGISTRY[name](**args)
    except KeyError:
        result = f"工具不存在: {name}"   # 模型编了工具名，如实告诉它
    except Exception as e:
        result = f"工具执行出错: {e}"     # 把错误喂回模型，让它自己调整
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


# ---------- 核心循环：单轮问答（在已有历史上继续） ----------
def chat_once(messages: list, question: str, emit=console_emit) -> str:
    """把用户问题追加到 messages，跑完工具循环，返回最终答案。
    历史留在 messages 里，实现多轮记忆。"""
    messages[:] = trim_history(messages)   # 原地裁剪，历史不无限膨胀
    messages.append({"role": "user", "content": question})

    last_call_key = None   # 循环检测：上一次调用的指纹（工具名+参数）
    for round_no in range(1, MAX_ROUNDS + 1):
        msg = chat_with_retry(messages, use_tools=True, emit=emit)
        messages.append(msg)  # 模型的回复（可能含 tool_calls）必须放回历史

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            return msg["content"]  # 正常出口：模型给了最终答案

        for call in tool_calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]  # 已是 dict
            emit({"type": "tool", "round": round_no, "text": f"{name}({args})"})

            result = call_tool(name, args)
            # 防循环闸①：相同工具+相同参数连续 2 次 -> 注入收敛提示
            key = (name, json.dumps(args, sort_keys=True))
            if key == last_call_key:
                result += ("（注意：你刚刚已用相同参数调用过此工具，结果不会变化，"
                           "请基于已有信息直接回答用户，不要再调用）")
            last_call_key = key
            messages.append({"role": "tool", "content": result})

    # 防循环闸②：达到上限 -> 去掉 tools 再调一次，强制收口
    emit({"type": "info", "text": f"已达 {MAX_ROUNDS} 轮上限，去掉工具强制收口"})
    msg = chat_with_retry(messages, use_tools=False, emit=emit)
    messages.append(msg)
    return msg["content"]


# 兼容旧接口（agent_selftest.py 还在用它）：一次性问答
def agent(question: str) -> str:
    return chat_once([{"role": "system", "content": SYSTEM_PROMPT}], question)


# ---------- 多轮对话入口 ----------
def repl():
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"多轮对话已就绪（模型 {MODEL}）。/new 重置，/help 帮助，/exit 退出。")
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
            chat_once(messages, q)
            print()   # 答案已流式打印，这里只补一个换行
        except KeyboardInterrupt:
            print("\n[已取消] 本轮中断，对话历史保留。")
        except Exception as e:
            print(f"\n[出错] {e}")


if __name__ == "__main__":
    proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    if proxy:
        print(f"[提示] 检测到系统代理 {proxy}，Ollama 走直连")
    if len(sys.argv) > 1:
        try:
            agent(" ".join(sys.argv[1:]))
            print()
        except KeyboardInterrupt:
            print("\n[已取消]")
        except Exception as e:
            print(f"\n[出错] {e}")
    else:
        repl()

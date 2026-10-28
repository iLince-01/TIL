# -*- coding: utf-8 -*-
"""
带 tool call 的单轮对话 Agent（无框架，纯 Ollama）
=================================================
运行前提：
    ollama pull qwen2.5:7b      # 工具调用建议 7b，3b 偶尔会瞎编参数
    pip install ollama
运行：
    python agent_v1.py

多轮对话：
    直接连续提问即可，模型记得之前说过什么（如"上海"）。
    /new   重置对话
    /exit  退出

真实天气（可选）：
    set OPENWEATHER_API_KEY=你的key   # 不设置则用模拟数据（结果里带 source:stub 标记）
"""
import json
import os

import ollama

MODEL = os.environ.get("AGENT_MODEL", "qwen2.5:7b")
MAX_ROUNDS = 5      # 单个问题内，最多允许模型连续调工具的轮数

SYSTEM_PROMPT = (
    "你是用户的本地私人助手，用中文简洁回答。"
    "天气、计算等事实信息必须通过工具获取，不要编造工具没有提供的数据。"
)

# ---------- 第 1 步：定义工具（就是普通 Python 函数） ----------
# mock数据
def get_weather(city: str) -> str:
    return json.dumps({"city": city,
                       "weather": "晴",
                       "temp": f"20°C",
                       "wind": f"10km/h",
                       "source": "mock（模拟数据）"},
                      ensure_ascii=False)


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


# ---------- 第 3 步：单轮问答 ----------
def chat_once(messages: list, question: str) -> str:
    messages.append({"role": "user", "content": question})

    for round_no in range(1, MAX_ROUNDS + 1):
        resp = ollama.chat(model=MODEL, messages=messages, tools=TOOL_SPECS)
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
                result = f"工具执行出错: {e}"  # 把错误喂回模型，让它自己调整
            # 已是字符串就直接用，避免重复 json.dumps 造成双重转义
            content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
            messages.append({"role": "tool", "content": content})
    print(f"达到工具调用轮数上限，不允许工具调用，根据现有信息返回。")
    resp = ollama.chat(model=MODEL, messages=messages)  # 不传 tools
    return resp["message"]["content"]


# 一次性问答
def agent(question: str) -> str:
    return chat_once([{"role": "system", "content": SYSTEM_PROMPT}], question)


if __name__ == "__main__":
    try:
        answer = agent("今天上海青浦天气怎么样，12+92是多少")
    except Exception as e:
        answer = f"出错了: {e}（模型或 Ollama 服务不可用？）"
    print(f"{answer}")


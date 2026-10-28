# -*- coding: utf-8 -*-
"""自测：用桩模块模拟 Ollama，验证 agent_v1 的循环逻辑（不需要真模型）"""
import sys
import types

# 构造假的 ollama 模块，模拟模型的三次响应
fake = types.ModuleType("ollama")
_round = {"n": 0}


def fake_chat(model, messages, tools=None):
    _round["n"] += 1
    n = _round["n"]
    print(f"  [fake-llm] 第 {n} 次调用，收到 {len(messages)} 条消息")
    if n == 1:
        return {"message": {"role": "assistant", "content": "",
                            "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "上海"}}}]}}
    if n == 2:
        return {"message": {"role": "assistant", "content": "",
                            "tool_calls": [{"function": {"name": "add", "arguments": {"a": 123, "b": 456}}}]}}
    # 第三次：检查 tool 消息确实回传到了上下文
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    print(f"  [fake-llm] 上下文中 tool 消息数: {len(tool_msgs)} -> {[m['content'] for m in tool_msgs]}")
    return {"message": {"role": "assistant",
                        "content": "上海今天晴，26°C，适合跑步。123 + 456 = 579。"}}


fake.chat = fake_chat
sys.modules["ollama"] = fake

import agent_v1

print("=== 开始运行 Agent ===")
answer = agent_v1.agent("上海今天天气怎么样？适合跑步吗？另外帮我算一下 123 + 456")
print("=== 最终回答 ===")
print(answer)

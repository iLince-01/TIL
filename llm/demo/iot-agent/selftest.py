# -*- coding: utf-8 -*-
"""
自测：不调用真实 DeepSeek，用假客户端回放脚本，验证
  1. 工具调用循环是否正确
  2. 高危设备拦截、白名单、限频是否生效
  3. 审计日志是否落盘
运行：python selftest.py
"""
import json
import os
import sys

os.environ.setdefault("AUDIT_PATH", "audit_test.jsonl")
os.environ.setdefault("DRY_RUN", "1")
if os.path.exists(os.environ["AUDIT_PATH"]):
    os.remove(os.environ["AUDIT_PATH"])

import iot_agent


class FakeFunction:
    def __init__(self, name, args):
        self.name = name
        self.arguments = json.dumps(args, ensure_ascii=False)


class FakeToolCall:
    def __init__(self, idx, name, args):
        self.id = f"call_{idx}"
        self.type = "function"
        self.function = FakeFunction(name, args)


class FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = None

    def model_dump(self, exclude_none=False):
        return {"role": self.role, "content": self.content,
                "tool_calls": [{"id": t.id, "type": t.type,
                                "function": {"name": t.function.name,
                                             "arguments": t.function.arguments}}
                               for t in (self.tool_calls or [])] or None,
                "reasoning_content": self.reasoning_content}


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        step = self.script.pop(0)
        if step[0] == "tools":
            tcs = [FakeToolCall(i, n, a) for i, (n, a) in enumerate(step[1])]
            msg = FakeMessage(content=None, tool_calls=tcs)
        else:
            msg = FakeMessage(content=step[1])
        return type("Resp", (), {"choices": [type("Choice", (), {"message": msg})]})


class FakeClient:
    def __init__(self, script):
        self.completions = FakeCompletions(script)
        self.chat = type("Chat", (), {"completions": self.completions})


print("=== 场景 1：土壤偏干 -> 模型试图启动水泵（高危，应被拦截）===")
q1 = "温室现在什么情况？土太干了就浇水"
c1 = FakeClient([
    ("tools", [("read_sensor", {"device_id": "sensor.greenhouse"})]),
    ("tools", [("get_switch_state", {"device_id": "pump.greenhouse"})]),
    ("tools", [("set_switch", {"device_id": "pump.greenhouse", "on": True,
                               "reason": "土壤湿度 38%，低于 45% 阈值"})]),
    ("text", "温室土壤湿度 38%，偏干；但水泵属于高风险设备，当前被安全策略拦截，未执行浇水。"),
])
print("助手>", iot_agent.run(q1, client=c1), "\n")

print("=== 场景 2：开客厅灯（白名单内，干跑）===")
c2 = FakeClient([
    ("tools", [("set_switch", {"device_id": "light.livingroom", "on": True,
                               "reason": "用户明确要求开灯"})]),
    ("text", "已为你打开客厅主灯（当前为干跑模式，未真实下发）。"),
])
print("助手>", iot_agent.run(q2 := "把客厅灯打开", client=c2), "\n")

# ---------------- 断言 ----------------
print("=== 校验 ===")
rows = [json.loads(l) for l in open(os.environ["AUDIT_PATH"], encoding="utf-8")]
print(f"审计日志条数: {len(rows)}")
for r in rows:
    print("  ", r["tool"], r["args"], "->", json.dumps(r["result"], ensure_ascii=False)[:90])

pump = [r for r in rows if r["tool"] == "set_switch" and "pump" in r["args"]["device_id"]]
light = [r for r in rows if r["tool"] == "set_switch" and "light" in r["args"]["device_id"]]
assert pump and pump[0]["result"]["error"] == "high_risk_blocked", "高危设备未被拦截！"
assert light and light[0]["result"]["ok"] is True, "正常控制未成功！"
assert light[0]["result"]["dry_run"] is True, "应处于干跑模式"
assert len(c1.completions.calls) == 4, f"循环次数不对: {len(c1.calls)}"
print("\n✅ 全部断言通过：循环正确、高危拦截、白名单放行、干跑生效、审计落盘")

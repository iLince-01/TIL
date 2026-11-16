# -*- coding: utf-8 -*-
"""
基于 DeepSeek API 的 IoT 小 Agent
=================================
特点：
  1. 工具调用走 DeepSeek 官方 tool_calls 协议（OpenAI 兼容）
  2. 控制类操作有多层安全护栏：白名单 + 干跑 + 限频 + 高风险开关 + 审计日志
  3. 设备层是适配器，默认用内存模拟；接真实硬件只需改 _real_switch / _real_read

运行：
    set DEEPSEEK_API_KEY=sk-xxx
    永久写入：[Environment]::SetEnvironmentVariable("DEEPSEEK_API_KEY", "sk-你的key", "User")
    python iot_agent.py "温室现在什么情况？土太干了就浇水"
    python iot_agent.py "把客厅灯打开"

环境变量：
    DEEPSEEK_API_KEY   必填
    DS_MODEL           默认 deepseek-flash
    DRY_RUN            1=只说不做（默认），0=真的下发控制
    ALLOW_HIGH_RISK    1=允许控制水泵等高危设备（默认 0）
    MIN_INTERVAL       同一设备两次操作的冷却秒数（默认 3）
    AUDIT_PATH         审计日志路径，默认 audit.jsonl
"""
import json
import os
import time
from datetime import datetime

# ==================================================================
# 一、设备层（真实项目里这一层换成 MQTT / Modbus / HTTP 适配器）
# ==================================================================
DEVICES = {
    "light.livingroom": {"name": "客厅主灯", "type": "switch", "room": "客厅",
                         "on": False, "online": True},
    "plug.kettle": {"name": "智能插座-水壶", "type": "switch", "room": "厨房",
                    "on": False, "online": True},
    "pump.greenhouse": {"name": "温室水泵", "type": "switch", "room": "温室",
                        "on": False, "online": True, "risk": "high"},
    "sensor.greenhouse": {"name": "温室环境传感器", "type": "sensor", "room": "温室",
                          "online": True,
                          "metrics": {"temp": 26.4, "humidity": 61, "soil": 38}},
}

# 只有这里列出的设备允许被模型控制，其余一律拒绝（白名单优先于模型判断）
CONTROL_ALLOWLIST = {"light.livingroom", "plug.kettle", "pump.greenhouse"}

DRY_RUN = os.getenv("DRY_RUN", "1") == "1"
ALLOW_HIGH_RISK = os.getenv("ALLOW_HIGH_RISK", "0") == "1"
MIN_INTERVAL = float(os.getenv("MIN_INTERVAL", "3"))
AUDIT_PATH = os.getenv("AUDIT_PATH", "audit.jsonl")

_last_action = {}       # 限频：device_id -> 上次操作时间
_alarm_log = []         # 最近告警


def _ok(**kw):
    return json.dumps({"ok": True, **kw}, ensure_ascii=False)


def _err(code, message):
    return json.dumps({"ok": False, "error": code, "message": message}, ensure_ascii=False)


def _audit(tool, args, result):
    entry = {"ts": datetime.now().isoformat(timespec="seconds"),
             "tool": tool, "args": args, "result": result, "dry_run": DRY_RUN}
    try:
        with open(AUDIT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"[warn] 审计日志写入失败: {e}")


# ---------- 工具实现 ----------
def list_devices() -> str:
    """列出所有设备及其在线状态（不含具体读数，读数请用 read_sensor）。"""
    items = [{"device_id": did, "name": d["name"], "type": d["type"],
              "room": d.get("room", ""), "online": d["online"]}
             for did, d in DEVICES.items()]
    return _ok(count=len(items), devices=items)


def read_sensor(device_id: str) -> str:
    """读取传感器的当前读数。"""
    dev = DEVICES.get(device_id)
    if not dev:
        return _err("unknown_device", f"设备 {device_id} 不存在，请先 list_devices")
    if dev["type"] != "sensor":
        return _err("not_a_sensor", f"{device_id} 不是传感器，开关状态请用 get_switch_state")
    if not dev["online"]:
        return _err("offline", f"{device_id} 离线，读数不可信")
    _audit("read_sensor", {"device_id": device_id}, dev["metrics"])
    return _ok(device_id=device_id, ts=datetime.now().isoformat(timespec="seconds"),
               metrics=dev["metrics"])


def get_switch_state(device_id: str) -> str:
    dev = DEVICES.get(device_id)
    if not dev:
        return _err("unknown_device", f"设备 {device_id} 不存在")
    return _ok(device_id=device_id, name=dev["name"], on=dev.get("on"))


def set_switch(device_id: str, on: bool, reason: str) -> str:
    """执行开关控制。reason 是模型必须给出的操作理由，会写入审计日志。"""
    args = {"device_id": device_id, "on": on, "reason": reason}
    dev = DEVICES.get(device_id)

    if not dev:
        result = _err("unknown_device", f"设备 {device_id} 不存在，拒绝执行")
    elif dev["type"] != "switch":
        result = _err("not_a_switch", f"{device_id} 不是开关设备")
    elif device_id not in CONTROL_ALLOWLIST:
        result = _err("not_controllable", f"{device_id} 不在可控白名单内")
    elif not dev["online"]:
        result = _err("offline", f"{device_id} 离线，无法下发指令")
    elif dev.get("risk") == "high" and not ALLOW_HIGH_RISK:
        result = _err("high_risk_blocked",
                      f"{device_id} 属于高风险设备，需设置 ALLOW_HIGH_RISK=1 才能控制")
    else:
        now = time.time()
        wait = MIN_INTERVAL - (now - _last_action.get(device_id, 0))
        if wait > 0:
            result = _err("rate_limited", f"操作过于频繁，请 {wait:.1f} 秒后再试")
        else:
            _last_action[device_id] = now
            if DRY_RUN:
                result = _ok(dry_run=True, device_id=device_id,
                             would_set="on" if on else "off", note="干跑模式，未真实下发")
            else:
                _real_switch(device_id, on)
                dev["on"] = on
                result = _ok(dry_run=False, device_id=device_id, on=on)

    _audit("set_switch", args, json.loads(result))
    return result


def get_alarms() -> str:
    """返回最近的告警列表（演示用；真实项目接告警表/消息队列）。"""
    return _ok(count=len(_alarm_log), alarms=_alarm_log[-10:])


def _real_switch(device_id: str, on: bool):
    """真实硬件适配点。MQTT 示例：
        import paho.mqtt.publish as publish
        publish.single(f"home/{device_id}/set", "ON" if on else "OFF",
                       hostname=os.getenv("MQTT_HOST", "localhost"))
    """
    raise NotImplementedError("请在此接入 MQTT / Modbus / 厂商 HTTP API") #抛出异常


TOOL_MAP = {
    "list_devices": list_devices,
    "read_sensor": read_sensor,
    "get_switch_state": get_switch_state,
    "set_switch": set_switch,
    "get_alarms": get_alarms,
}

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "list_devices",
        "description": "列出所有设备及其 id、类型、房间、在线状态",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "read_sensor",
        "description": "读取传感器当前读数（温度、湿度、土壤湿度等）",
        "parameters": {"type": "object",
                       "properties": {"device_id": {"type": "string", "description": "传感器设备 id"}},
                       "required": ["device_id"]}}},
    {"type": "function", "function": {
        "name": "get_switch_state",
        "description": "查询某个开关设备当前是开还是关",
        "parameters": {"type": "object",
                       "properties": {"device_id": {"type": "string"}},
                       "required": ["device_id"]}}},
    {"type": "function", "function": {
        "name": "set_switch",
        "description": "控制开关设备的开或关。必须给出 reason，说明为什么执行这个操作",
        "parameters": {"type": "object",
                       "properties": {
                           "device_id": {"type": "string", "description": "开关设备 id"},
                           "on": {"type": "boolean", "description": "true 打开，false 关闭"},
                           "reason": {"type": "string", "description": "操作理由，会写入审计日志"}},
                       "required": ["device_id", "on", "reason"]}}},
    {"type": "function", "function": {
        "name": "get_alarms",
        "description": "获取最近的设备告警",
        "parameters": {"type": "object", "properties": {}}}},
]

SYSTEM_PROMPT = """你是一个家庭/温室 IoT 助手，通过工具操作用户的设备。

规则（必须遵守）：
1. 所有设备状态和读数必须来自工具，禁止编造；不确定就先 list_devices。
2. 控制设备前先用 read_sensor / get_switch_state 确认当前状态，并给出 reason。
3. 工具返回 ok=false 时，如实告知用户失败原因，禁止假装成功。
4. 一次只做用户要求的事，不要顺手操作别的设备。
5. 回答用中文，简洁，先说结论再给依据。"""


# ==================================================================
# 二、Agent 主循环（DeepSeek 专有细节都在这里）
# ==================================================================
def _get_client():
    from openai import OpenAI  # 延迟导入，方便无依赖时跑自测
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("请先设置 DEEPSEEK_API_KEY 环境变量")
    return OpenAI(api_key=key, base_url="https://api.deepseek.com")


def run(question: str, client=None, max_rounds: int = 6, verbose: bool = True) -> str:
    client = client or _get_client()
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]

    for rnd in range(1, max_rounds + 1):
        resp = client.chat.completions.create(
            model=os.getenv("DS_MODEL", "deepseek-flash"),
            messages=messages,
            tools=TOOL_SPECS,
            # 控制类场景要低延迟，关掉思考模式；需要复杂推理时去掉这行
            extra_body={"thinking": {"type": "disabled"}},
        )
        msg = resp.choices[0].message

        # 关键：整条 assistant 消息原样回填。开启思考模式时，
        # reasoning_content 必须完整带回，否则下一次请求 400。
        messages.append(msg.model_dump(exclude_none=False))

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            return msg.content or ""

        for tc in tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if verbose:
                print(f"  [round {rnd}] {name}({json.dumps(args, ensure_ascii=False)})")

            fn = TOOL_MAP.get(name)
            if fn is None:
                content = _err("unknown_tool", f"没有名为 {name} 的工具")
            else:
                try:
                    content = fn(**args)
                except TypeError as e:
                    content = _err("bad_arguments", f"参数不匹配: {e}")
                except Exception as e:
                    content = _err("tool_crashed", f"{type(e).__name__}: {e}")

            messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})

    return "已达到最大工具调用轮数，任务未完成。"


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "温室现在什么情况？土太干了就浇水"
    print(f"用户> {q}\n")
    print(f"助手> {run(q)}")

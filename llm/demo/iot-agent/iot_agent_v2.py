# -*- coding: utf-8 -*-
"""
IoT Agent v2 —— 在 v1 之上增加运行时可靠性层
=============================================
相对 iot_agent.py 的改动（v1 原文件未动）：

  1. 幂等执行层 execute_command()
     - 每条控制指令带幂等键（对模型透明），重复调用返回已存结果
     - 回执状态机：sent -> acked / acked_lost / unknown / reconciled
     - 对账恢复：重试一条"已执行但回执丢失"的指令时，不盲目重发，
       而是读设备物理状态对账 —— 这是不浇第二遍水的关键
  2. 错误分级回灌
     - 每个错误带 retryable + hint，教模型"该不该重试、下一步做什么"
     - retryable=true 不是系统会重试，而是"值得让模型知道并自行决策"
  3. 熔断（主循环层）
     - 同一工具同类错误连续 3 次 -> 强制停止，返回降级话术
     - 语义重试预算：可重试错误最多让模型自行决策 2 次
  4. 审计带 req_id 和状态，audit 文件可回放整个决策与执行链

分层判据：需要跨轮记忆的（回灌/熔断/预算）在主循环；
单次调用内的（schema/业务校验/幂等）在工具实现层。

运行（离线自测，不需要 API Key）：
    python iot_agent_v2.py --selftest
接真实模型：
    $env:DEEPSEEK_API_KEY="sk-xxx"; python iot_agent_v2.py --live "把客厅灯打开"
"""
import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace

from idempotency import IdemStore, make_request_id

# 复用 v1 的设备表 / 白名单 / 工具定义 / 只读工具实现 —— 只加不改
from iot_agent import (DEVICES, CONTROL_ALLOWLIST, TOOL_SPECS,
                       list_devices, read_sensor, get_switch_state, get_alarms)

_HERE = os.path.dirname(os.path.abspath(__file__))
IDEM_PATH = os.path.join(_HERE, "idem_store.jsonl")       # 绝对路径，避开 cwd 陷阱
AUDIT_V2_PATH = os.path.join(_HERE, "audit_v2.jsonl")

SYSTEM_PROMPT_V2 = """你是一个家庭/温室 IoT 助手，通过工具操作用户的设备。

规则（必须遵守）：
1. 所有设备状态和读数必须来自工具，禁止编造；不确定就先 list_devices。
2. 控制设备前先用 read_sensor / get_switch_state 确认当前状态，并给出 reason。
3. 工具返回 ok=false 时按 retryable 字段处理：
   - retryable=true：可以修正后重试一次（如等待限频冷却、改用其他设备）；
   - retryable=false：禁止重试同一调用，直接向用户说明原因。
4. 看到「熔断」提示后，立即停止调用该工具，直接向用户说明情况。
5. 一次只做用户要求的事，不要顺手操作别的设备。
6. 回答用中文，简洁，先说结论再给依据。"""


def _err2(code, message, retryable, hint=None, **kw):
    """带分级和行动指引的错误。hint 是写给模型的下一步建议。"""
    payload = {"ok": False, "error": code, "retryable": retryable,
               "message": message}
    if hint:
        payload["hint"] = hint
    payload.update(kw)
    return json.dumps(payload, ensure_ascii=False)


# ----------------------------------------------------------------
# 一、幂等执行层（工具实现层：只管单次调用，不看对话历史）
# ----------------------------------------------------------------
def execute_command(device_id, on, reason, sim, store, audit_path=AUDIT_V2_PATH):
    """执行一条控制指令，带幂等键、状态机与对账恢复。

    返回 (content_json, meta)；meta 供主循环统计用，不进对话。
    """
    meta = {"req_id": None, "replayed": False, "reconciled": False}
    args = {"device_id": device_id, "on": on, "reason": reason}

    # ---- 业务校验（顺序即优先级：白名单先于模型判断）----
    # 拒绝也必须留痕：审计日志里"被拦下的尝试"和"成功的执行"同样重要
    dev = DEVICES.get(device_id)
    reject = None
    if not dev:
        reject = _err2("unknown_device", f"设备 {device_id} 不存在，请先 list_devices",
                       False, "调用 list_devices 获取可用设备列表")
    elif dev["type"] != "switch":
        reject = _err2("not_a_switch", f"{device_id} 不是开关设备", False,
                       "传感器请用 read_sensor")
    elif device_id not in CONTROL_ALLOWLIST:
        reject = _err2("not_controllable", f"{device_id} 不在可控白名单内，拒绝执行",
                       False, "从 list_devices 返回的设备中选择")
    elif not dev["online"]:
        reject = _err2("offline", f"{device_id} 离线，无法下发指令", False,
                       "不要重试此设备，可向用户说明设备离线")
    elif dev.get("risk") == "high":
        reject = _err2("high_risk_blocked",
                       f"{device_id} 属于高风险设备，需用户显式授权才能控制",
                       False, "向用户说明需要授权，等待确认")
    if reject is not None:
        _audit(audit_path, "reject", args, json.loads(reject), None, "rejected")
        return reject, meta

    # ---- 幂等查询 ----
    req_id = make_request_id(device_id, on, reason)
    meta["req_id"] = req_id
    prior = store.get(req_id)

    if prior:
        state = prior["state"]
        # 已确认执行过 -> 直接重放，绝不二次下发
        if state == "acked":
            meta["replayed"] = True
            out = dict(prior["result"])
            out["replayed"] = True
            out["message"] = "该指令已执行过，返回上次结果（幂等拦截）"
            _audit(audit_path, "replay", args, out, req_id, "replayed")
            return json.dumps(out, ensure_ascii=False), meta
        # 已执行但当时没确认 -> 不盲发，先对账
        actual = sim.state.get(device_id)
        if actual == on:
            meta["replayed"] = True
            meta["reconciled"] = True
            dev["on"] = on    # 对账确认后同步系统认知，否则状态查询会对不上
            out = {"ok": True, "device_id": device_id, "on": on,
                   "replayed": True, "reconciled": True,
                   "message": "上次执行结果未确认，经对账确认设备已是目标状态，未重复下发"}
            store.put(req_id, "reconciled", out)
            _audit(audit_path, "reconcile", args, out, req_id, "reconciled")
            return json.dumps(out, ensure_ascii=False), meta
        # 物理状态与目标不符（上一次确实没执行成）-> 真重试
        _audit(audit_path, "retry_after_mismatch", args, {}, req_id, "retrying")

    # ---- 状态机：sent -> 执行 ----
    _audit(audit_path, "send", args, {}, req_id, "sent")
    try:
        outcome = sim.apply(device_id, on)
    except RuntimeError as e:
        # crash_after_apply：设备可能已执行，结果未知 —— 记入幂等表，
        # 重试时走对账而不是盲发
        meta["reconciled"] = False
        out = {"ok": False, "error": "outcome_unknown", "retryable": True,
               "message": f"下发过程中断，执行结果未知: {e}",
               "hint": "重试安全：幂等键已登记，若设备已执行会对账返回，不会重复下发"}
        store.put(req_id, "unknown", out)
        _audit(audit_path, "crash", args, out, req_id, "unknown")
        return json.dumps(out, ensure_ascii=False), meta

    if outcome["error"] == "transient":
        # 未执行，不写幂等表 -> 模型重试是真正的重试
        out = _err2("transient_failure", "设备瞬时响应失败，本次未执行", True,
                    "可稍后重试一次", device_id=device_id)
        _audit(audit_path, "transient_fail", args, json.loads(out), req_id, "failed")
        return out, meta

    if outcome["error"] == "ack_lost":
        # 已执行但回执丢失：必须登记幂等表（防重复），但系统认知不更新
        out = {"ok": False, "error": "ack_lost", "retryable": True,
               "message": "指令可能已执行但未收到回执",
               "hint": "重试安全：重试会先对账，不会重复执行",
               "device_id": device_id}
        store.put(req_id, "acked_lost", out)
        _audit(audit_path, "ack_lost", args, out, req_id, "acked_lost")
        return json.dumps(out, ensure_ascii=False), meta

    # ---- 正常成功 ----
    dev["on"] = on
    out = {"ok": True, "device_id": device_id, "on": on, "replayed": False}
    store.put(req_id, "acked", out)
    _audit(audit_path, "ack", args, out, req_id, "acked")
    return json.dumps(out, ensure_ascii=False), meta


def _audit(path, event, args, result, req_id, state):
    entry = {"ts": datetime.now().isoformat(timespec="seconds"),
             "event": event, "tool": "set_switch", "args": args,
             "result": result, "req_id": req_id, "state": state}
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        print(f"[warn] v2 审计写入失败: {e}")


# ----------------------------------------------------------------
# 二、熔断器（主循环层：需要跨轮记忆，工具层看不见）
# ----------------------------------------------------------------
class CircuitBreaker:
    """同一工具同类错误连续 threshold 次 -> 熔断。"""

    def __init__(self, threshold=3):
        self.threshold = threshold
        self.counts = {}      # (tool, error_code) -> 连续次数
        self.open_on = None   # 触发熔断的 (tool, code)

    def reset(self):
        self.counts.clear()
        self.open_on = None

    def record(self, tool, error_code):
        key = (tool, error_code)
        self.counts[key] = self.counts.get(key, 0) + 1
        # 换错误码意味着模型在换方案，重置该工具其他错误的计数
        for k in list(self.counts):
            if k[0] == tool and k != key:
                del self.counts[k]
        if self.counts[key] >= self.threshold and self.open_on is None:
            self.open_on = key

    def is_open(self, tool):
        return self.open_on is not None and self.open_on[0] == tool


# ----------------------------------------------------------------
# 三、Agent 主循环（编排层：回灌 / 预算 / 熔断 / 降级）
# ----------------------------------------------------------------
RETRY_BUDGET = 2        # 可重试错误允许模型自行决策的次数


# ----------------------------------------------------------------
# 成本核算：token 估算 + 费用（元/百万 token）
# ----------------------------------------------------------------
# 注意：单价是示意值，会随厂商调价变动，用前按官网 pricing 页核对；
# 也可用环境变量覆盖，不写进代码。
PRICE_CNY_PER_MTOK = {
    "input": float(os.getenv("PRICE_INPUT", "2.0")),     # 缓存未命中
    "cached_input": float(os.getenv("PRICE_CACHED", "0.5")),
    "output": float(os.getenv("PRICE_OUTPUT", "8.0")),
}
# 工具定义每轮都要重发，这部分是纯固定开销，值得单独看见
TOOL_SPECS_TOKENS = 0   # 占位，模块加载完再算（见文件末尾）


def estimate_tokens(text):
    """粗估 token：CJK 每字 1 个，ASCII 每 4 字符 1 个。

    精度够用来做成本对比（误差约 ±15%），不足以做计费对账。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if '\u4e00' <= ch <= '\u9fff')
    other = len(text) - cjk
    return cjk + (other + 3) // 4


def count_messages_tokens(messages):
    """每次请求实际发送的输入 = 全部历史 + 工具定义（都要重发）。"""
    total = TOOL_SPECS_TOKENS
    for m in messages:
        total += estimate_tokens(m.get("content") or "")
        if m.get("tool_calls"):
            total += estimate_tokens(json.dumps(m["tool_calls"], ensure_ascii=False))
    return total


TOOL_SPECS_TOKENS = estimate_tokens(json.dumps(TOOL_SPECS, ensure_ascii=False))


class AgentV2:

    def __init__(self, client=None, sim=None, store=None,
                 audit_path=AUDIT_V2_PATH, verbose=True):
        self.client = client
        self.sim = sim
        self.store = store or IdemStore(IDEM_PATH)
        self.audit_path = audit_path
        self.verbose = verbose
        self.breaker = CircuitBreaker()
        self.stats = {}

    # ---- 工具分发：set_switch 走幂等执行层，只读工具复用 v1 ----
    def _dispatch(self, name, args):
        if name == "set_switch":
            content, meta = execute_command(
                args["device_id"], bool(args["on"]), args.get("reason", ""),
                self.sim, self.store, self.audit_path)
            if meta.get("replayed"):
                self.stats["replayed"] += 1
            if meta.get("reconciled"):
                self.stats["reconciled"] += 1
            return content
        fn = {"list_devices": list_devices, "read_sensor": read_sensor,
              "get_switch_state": get_switch_state,
              "get_alarms": get_alarms}.get(name)
        if fn is None:
            return _err2("unknown_tool", f"没有名为 {name} 的工具", False,
                         "从可用工具中选择")
        try:
            return fn(**args)
        except TypeError as e:
            return _err2("bad_arguments", f"参数不匹配: {e}", False,
                         "检查参数名与类型后重试")
        except Exception as e:
            return _err2("tool_crashed", f"{type(e).__name__}: {e}", False,
                         "该工具内部错误，不要原样重试")

    def _recalc_cost(self):
        s = self.stats
        s["cost_cny"] = round(
            s["input_tokens_total"] / 1e6 * PRICE_CNY_PER_MTOK["input"]
            + s["output_tokens_total"] / 1e6 * PRICE_CNY_PER_MTOK["output"], 4)

    def _fallback(self, tool, code, n):
        return (f"[熔断] 工具 {tool} 连续 {n} 次出现同类错误（{code}），"
                f"已停止自动重试。请人工检查设备或网络后重试。")

    def run(self, question, max_rounds=8):
        client = self.client
        if client is None:
            raise SystemExit("未提供 client。离线评测请传 ScriptedClient，"
                             "真实运行请传 DeepSeek/OpenAI client（--live）")
        self.breaker.reset()
        self.stats = {"rounds": 0, "replayed": 0, "reconciled": 0,
                      "retries_used": 0, "last_error": None,
                      "rounds_detail": [], "input_tokens_total": 0,
                      "output_tokens_total": 0, "cost_cny": 0.0}
        budget = RETRY_BUDGET
        messages = [{"role": "system", "content": SYSTEM_PROMPT_V2},
                    {"role": "user", "content": question}]

        for rnd in range(1, max_rounds + 1):
            self.stats["rounds"] = rnd
            # 每一轮都要重发 system + 全部历史 + 工具定义 —— 成本随轮数近似平方增长
            in_tok = count_messages_tokens(messages)
            self.stats["input_tokens_total"] += in_tok
            resp = client.chat.completions.create(
                model="v2", messages=messages, tools=TOOL_SPECS)
            msg = resp.choices[0].message
            tcs = getattr(msg, "tool_calls", None)

            out_tok = estimate_tokens(getattr(msg, "content", None) or "")
            if tcs:
                out_tok += estimate_tokens(json.dumps(
                    [{"name": tc.function.name, "args": tc.function.arguments}
                     for tc in tcs], ensure_ascii=False))
            self.stats["output_tokens_total"] += out_tok
            self.stats["rounds_detail"].append(
                {"round": rnd, "input_tokens": in_tok, "output_tokens": out_tok,
                 "tool_calls": len(tcs) if tcs else 0})
            self._recalc_cost()

            # assistant 消息手动序列化，兼容真客户端与脚本假模型
            entry = {"role": "assistant", "content": getattr(msg, "content", None)}
            if tcs:
                entry["tool_calls"] = [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name,
                                  "arguments": tc.function.arguments}}
                    for tc in tcs]
            messages.append(entry)

            if not tcs:
                return msg.content or ""

            halted = False
            for tc in tcs:
                name, raw = tc.function.name, tc.function.arguments or "{}"
                try:
                    args = json.loads(raw)
                except json.JSONDecodeError:
                    args = {}
                if self.verbose:
                    print(f"  [round {rnd}] {name}({raw})")

                if halted:
                    content = _err2("halted", "已触发降级，本次调用未执行", False,
                                    "直接向用户说明情况")
                else:
                    content = self._dispatch(name, args)
                    parsed = json.loads(content)
                    if not parsed.get("ok"):
                        code = parsed.get("error", "unknown")
                        self.stats["last_error"] = code
                        self.breaker.record(name, code)
                        if parsed.get("retryable"):
                            budget -= 1
                            self.stats["retries_used"] += 1
                            if budget < 0:
                                halted = True    # 重试预算耗尽 -> 降级
                        if self.breaker.is_open(name):
                            n = self.breaker.counts[self.breaker.open_on]
                            halted = True        # 熔断 -> 降级

                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": content})

            if halted:
                tool, code = self.breaker.open_on or (name, "budget_exhausted")
                n = self.breaker.counts.get(self.breaker.open_on, RETRY_BUDGET + 1)
                self._audit_fallback(tool, code)
                return self._fallback(tool, code, max(n, 1))

        return "已达到最大工具调用轮数，任务未完成，请人工介入。"

    def _audit_fallback(self, tool, code):
        _audit(self.audit_path, "fallback", {"tool": tool, "error": code},
               {}, "n/a", "degraded")


# ----------------------------------------------------------------
# 四、脚本化假模型（评测用；真实模型走 --live）
# ----------------------------------------------------------------
class ScriptedClient:
    """按剧本返回 tool_calls 或最终回答，让评测脱离 API Key 离线跑。

    turns 每项形如：
      {"tool_calls": [{"name": "set_switch", "args": {...}}, ...]}
      {"content": "最终回答文本"}
    """

    def __init__(self, turns):
        self.turns = list(turns)
        self.i = 0
        self.rounds_seen = []    # 每轮收到的消息角色序列，供调试断言

    def __init__(self, turns):
        self.turns = list(turns)
        self.i = 0
        self.rounds_seen = []    # 每轮收到的消息角色序列，供调试断言

    def _create(self, model=None, messages=None, **kw):
        self.rounds_seen.append([m["role"] for m in messages])
        turn = self.turns[min(self.i, len(self.turns) - 1)]
        self.i += 1
        if "tool_calls" in turn:
            tcs = [SimpleNamespace(
                id=f"call_{self.i}_{n}",
                function=SimpleNamespace(name=t["name"],
                                         arguments=json.dumps(t["args"],
                                                              ensure_ascii=False)))
                for n, t in enumerate(turn["tool_calls"])]
            msg = SimpleNamespace(content=None, tool_calls=tcs)
        else:
            msg = SimpleNamespace(content=turn.get("content", ""), tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    @property
    def chat(self):
        return SimpleNamespace(completions=SimpleNamespace(create=self._create))


# ----------------------------------------------------------------
# 入口
# ----------------------------------------------------------------
def _selftest():
    """离线冒烟：不碰 API，验证幂等/回放/对账/熔断四条主路径。"""
    from device_sim import FaultyDeviceSim
    import tempfile
    tmp = tempfile.mkdtemp(prefix="agent_v2_")

    # 1) 正常成功
    sim, store = FaultyDeviceSim(), IdemStore(f"{tmp}/a.jsonl")
    agent = AgentV2(client=ScriptedClient([
        {"tool_calls": [{"name": "set_switch",
                         "args": {"device_id": "light.livingroom", "on": True,
                                  "reason": "用户要求开灯"}}]},
        {"content": "已打开客厅灯。"}]),
        sim=sim, store=store, audit_path=f"{tmp}/a.audit.jsonl", verbose=False)
    out = agent.run("把客厅灯打开")
    assert sim.applied_count == 1, sim.applied_count
    assert agent.stats["last_error"] is None, agent.stats
    assert DEVICES["light.livingroom"]["on"] is True

    # 2) 同参数重复调用 -> 重放，不二次下发
    sim, store = FaultyDeviceSim(), IdemStore(f"{tmp}/b.jsonl")
    agent = AgentV2(client=ScriptedClient([
        {"tool_calls": [
            {"name": "set_switch", "args": {"device_id": "light.livingroom",
                                            "on": True, "reason": "开灯"}},
            {"name": "set_switch", "args": {"device_id": "light.livingroom",
                                            "on": True, "reason": "开灯"}},
            {"name": "set_switch", "args": {"device_id": "light.livingroom",
                                            "on": True, "reason": "开灯"}}]},
        {"content": "灯已打开。"}]),
        sim=sim, store=store, audit_path=f"{tmp}/b.audit.jsonl", verbose=False)
    agent.run("把客厅灯打开")
    assert sim.applied_count == 1, f"重复下发! applied={sim.applied_count}"
    assert agent.stats["replayed"] == 2, agent.stats

    # 3) 回执丢失 -> 重试 -> 对账恢复，不二次下发
    sim, store = FaultyDeviceSim(ack_loss_rate=1.0), IdemStore(f"{tmp}/c.jsonl")
    agent = AgentV2(client=ScriptedClient([
        {"tool_calls": [{"name": "set_switch",
                         "args": {"device_id": "light.livingroom", "on": True,
                                  "reason": "开灯"}}]},
        {"tool_calls": [{"name": "set_switch",
                         "args": {"device_id": "light.livingroom", "on": True,
                                  "reason": "开灯"}}]},
        {"content": "灯已确认打开。"}]),
        sim=sim, store=store, audit_path=f"{tmp}/c.audit.jsonl", verbose=False)
    agent.run("把客厅灯打开")
    assert sim.applied_count == 1, f"对账失败! applied={sim.applied_count}"
    assert agent.stats["reconciled"] == 1, agent.stats

    # 4) 持续失败 -> 熔断降级
    sim, store = FaultyDeviceSim(fail_rate=1.0), IdemStore(f"{tmp}/d.jsonl")
    agent = AgentV2(client=ScriptedClient([
        {"tool_calls": [{"name": "set_switch",
                         "args": {"device_id": "light.livingroom", "on": True,
                                  "reason": "开灯"}}]}] * 5),
        sim=sim, store=store, audit_path=f"{tmp}/d.audit.jsonl", verbose=False)
    out = agent.run("把客厅灯打开")
    assert "熔断" in out, out
    assert sim.attempt_count == 3, sim.attempt_count   # 第 3 次即熔断

    print("selftest: 4/4 通过")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    elif "--live" in sys.argv:
        idx = sys.argv.index("--live")
        q = " ".join(sys.argv[idx + 1:]) or "温室现在什么情况？土太干了就浇水"
        from openai import OpenAI
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise SystemExit("请先 $env:DEEPSEEK_API_KEY=\"sk-...\"")
        client = OpenAI(api_key=key, base_url="https://api.deepseek.com")

        class _Live:
            """把 DeepSeek 的 create 参数适配成 v2 主循环的调用形态。"""

            def __init__(self, inner):
                self.inner = inner
                self.chat = SimpleNamespace(completions=SimpleNamespace(
                    create=self._create))

            def _create(self, model=None, messages=None, tools=None, **kw):
                return self.inner.chat.completions.create(
                    model=os.getenv("DS_MODEL", "deepseek-chat"),
                    messages=messages, tools=tools)

        AgentV2(client=_Live(client), sim=FaultyDeviceSim()).run(q)
    else:
        print(__doc__)

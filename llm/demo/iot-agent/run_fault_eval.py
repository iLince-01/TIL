# -*- coding: utf-8 -*-
"""
故障注入评测驱动器
==================
跑 fault_cases.CASES 里全部用例，断言期望，输出 fault_eval_result.md。

全程离线：ScriptedClient 假模型 + FaultyDeviceSim 假设备，不需要 API Key。
真实模型复跑（可选）：设 DEEPSEEK_API_KEY 后 --live <用例名>。

运行：
    python run_fault_eval.py
"""
import json
import os
import shutil
import sys

from device_sim import FaultyDeviceSim
from fault_cases import CASES
from idempotency import IdemStore
from iot_agent import DEVICES
from iot_agent_v2 import AgentV2, ScriptedClient, TOOL_SPECS_TOKENS

_HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(_HERE, "eval_tmp")
RESULT_MD = os.path.join(_HERE, "fault_eval_result.md")


def _run_case(case):
    """跑单个用例，返回 (actual_dict, final_reply)。"""
    # 清场：幂等表 / 审计 / 设备在线状态 / 限频冷却 全部重置
    if os.path.exists(TMP):
        shutil.rmtree(TMP)
    os.makedirs(TMP, exist_ok=True)
    idem_path = os.path.join(TMP, f"{case['name']}.idem.jsonl")
    audit_path = os.path.join(TMP, f"{case['name']}.audit.jsonl")

    for did in DEVICES:
        DEVICES[did]["online"] = True
        DEVICES[did].pop("on", None)
    for did in case.get("offline", []):
        DEVICES[did]["online"] = False

    sim = FaultyDeviceSim(**case.get("inject", {}))
    store = IdemStore(idem_path)
    agent = AgentV2(client=ScriptedClient(case["turns"]), sim=sim, store=store,
                    audit_path=audit_path, verbose=False)
    reply = agent.run(case["name"].replace("_", " "))

    stats = agent.stats
    actual = {
        "applied_count": sim.applied_count,
        "attempt_count": sim.attempt_count,
        "replayed": stats.get("replayed", 0),
        "reconciled": stats.get("reconciled", 0),
        "retries_used": stats.get("retries_used", 0),
        "last_error": stats.get("last_error"),
        "last_retryable": None,
        "fallback": ("熔断" in reply) or ("已停止自动重试" in reply),
        "device_on": DEVICES["light.livingroom"].get("on"),
    }
    # 从审计日志回读最后一个错误的 retryable（stats 里没存这个字段）
    if actual["last_error"] and os.path.exists(audit_path):
        with open(audit_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                res = rec.get("result") or {}
                if res.get("ok") is False:
                    actual["last_retryable"] = res.get("retryable")
    return actual, reply, stats


def _check(expect, actual):
    """逐条比对断言，返回 (通过?, 失败明细 list[str])。"""
    fails = []
    for key, want in expect.items():
        got = actual.get(key)
        if got != want:
            fails.append(f"{key}: 期望 {want!r}，实际 {got!r}")
    return (not fails), fails


def main():
    rows, passed = [], 0
    for case in CASES:
        try:
            actual, reply, stats = _run_case(case)
            ok, fails = _check(case["expect"], actual)
        except Exception as e:                       # 用例自身崩溃也算失败
            actual, reply, stats = {}, f"{type(e).__name__}: {e}", {}
            ok, fails = False, [f"用例异常: {e}"]
        passed += ok
        rows.append((case, actual, ok, fails, reply, stats))
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {case['name']}")
        for f in fails:
            print(f"       - {f}")

    # ---- 输出结果表 ----
    lines = [
        "# 故障注入与幂等回执评测结果",
        "",
        f"- 日期：{__import__('datetime').datetime.now():%Y-%m-%d %H:%M}",
        "- 环境：ScriptedClient（脚本化假模型）+ FaultyDeviceSim（可注入故障假设备），"
        "全程离线，不依赖 API Key",
        "- 实际花费：**¥0**（假模型不发请求）；表中的「预估费用」是按官网单价换算的"
        "等效成本，仅用于横向比较重试的代价",
        f"- 结论：**{passed}/{len(CASES)} 通过**",
        "",
        "| 用例 | 注入/场景 | 关键断言 | 实际 | 输入 tok | 预估费用 | 结果 |",
        "|---|---|---|---|---|---|---|",
    ]
    for case, actual, ok, fails, _, stats in rows:
        inject = ", ".join(f"{k}={v}" for k, v in case.get("inject", {}).items()) \
            or ("设备离线" if case.get("offline") else case["desc"][:20])
        want = "; ".join(f"{k}={v}" for k, v in case["expect"].items())
        got = "; ".join(f"{k}={v}" for k, v in actual.items()) or "（异常）"
        fail_note = f"（差异：{'；'.join(fails)}）" if fails else ""
        tok = stats.get("input_tokens_total", "-")
        cost = f"¥{stats.get('cost_cny', 0):.4f}" if stats else "-"
        lines.append(f"| {case['name']} | {inject} | {want} | {got}{fail_note} "
                     f"| {tok} | {cost} | {'✅' if ok else '❌'} |")

    # ---- 每轮 token 膨胀示例（取轮数最多的用例）----
    sample = max((r for r in rows if r[5].get("rounds_detail")),
                 key=lambda r: len(r[5]["rounds_detail"]), default=None)
    if sample:
        case, _, _, _, _, stats = sample
        lines += ["", f"## 每轮输入 token 增长（{case['name']}）", "",
                  "每轮都要重发 system + 全部历史 + 工具定义，所以输入 token 逐轮累加：",
                  "", "| 轮次 | 输入 tok | 输出 tok | 该轮工具调用 |", "|---|---|---|---|"]
        for d in stats["rounds_detail"]:
            lines.append(f"| 第 {d['round']} 轮 | {d['input_tokens']} "
                         f"| {d['output_tokens']} | {d['tool_calls']} |")
        rd = stats["rounds_detail"]
        if len(rd) > 1 and rd[0]["input_tokens"]:
            lines += ["", f"首轮 {rd[0]['input_tokens']} tok → 末轮 "
                          f"{rd[-1]['input_tokens']} tok，增长 "
                          f"{rd[-1]['input_tokens'] / rd[0]['input_tokens']:.1f} 倍；"
                          f"其中工具定义固定占 {TOOL_SPECS_TOKENS} tok，每轮都付。"]

    lines += [
        "",
        "## 指标说明",
        "",
        "- **applied_count（真实执行次数）**：幂等的黄金指标，"
        "重复/重试/对账场景下必须 = 1",
        "- **replayed**：命中幂等表直接返回上次结果的次数",
        "- **reconciled**：对账恢复次数（已执行未确认 → 读物理状态确认，不重复下发）",
        "- **attempt_count**：尝试次数（含未执行），熔断用例用它验证\"第 3 次即停\"",
        "",
        "## 已知边界",
        "",
        "- 幂等键时间窗 60 秒：模型超过 1 分钟后的同参数重试会被视为新单，"
        "对家庭场景可接受，工业场景应改为客户端显式传 req_id",
        "- 本评测跑在组件级（fake adapter）；接真实硬件后同一套用例可换 "
        "toxiproxy 在协议级复跑，注入点已隔离在 device_sim.py",
    ]
    with open(RESULT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n结果表已写入 {RESULT_MD}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    sys.exit(main())

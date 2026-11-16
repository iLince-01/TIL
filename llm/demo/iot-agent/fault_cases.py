# -*- coding: utf-8 -*-
"""
故障注入用例集（声明式）
========================
每个用例 = 注入配置 + 剧本（假模型的动作）+ 期望断言。
断言字段由 run_fault_eval.py 统一解释执行。

expect 可用字段：
  applied_count   真实执行次数（幂等的黄金指标）
  replayed        幂等重放次数
  reconciled      对账恢复次数
  last_error      最后一个错误码（None=无错误）
  last_retryable  最后一个错误的 retryable 值
  fallback        最终回答是否包含降级/熔断话术
  device_on       用例结束时设备的系统认知状态
"""

CASES = [
    {
        "name": "device_offline",
        "desc": "设备离线时下发指令，应被拒且模型不重试",
        "inject": {},
        "offline": ["light.livingroom"],
        "turns": [
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "light.livingroom", "on": True,
                                      "reason": "用户要求开灯"}}]},
            {"content": "客厅灯当前离线，无法控制，请检查设备电源。"},
        ],
        "expect": {"applied_count": 0, "replayed": 0,
                   "last_error": "offline", "last_retryable": False},
    },
    {
        "name": "duplicate_command",
        "desc": "同一指令一轮内重复下发 3 次，只真实执行 1 次",
        "inject": {},
        "offline": [],
        "turns": [
            {"tool_calls": [
                {"name": "set_switch",
                 "args": {"device_id": "light.livingroom", "on": True,
                          "reason": "开灯"}},
                {"name": "set_switch",
                 "args": {"device_id": "light.livingroom", "on": True,
                          "reason": "开灯"}},
                {"name": "set_switch",
                 "args": {"device_id": "light.livingroom", "on": True,
                          "reason": "开灯"}}]},
            {"content": "灯已打开。"},
        ],
        "expect": {"applied_count": 1, "replayed": 2,
                   "last_error": None, "device_on": True},
    },
    {
        "name": "partial_ack",
        "desc": "回执 100% 丢失：执行了但系统不知道，重试后靠对账恢复",
        "inject": {"ack_loss_rate": 1.0},
        "offline": [],
        "turns": [
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "light.livingroom", "on": True,
                                      "reason": "开灯"}}]},
            # 模型收到 ack_lost(retryable=true) 后重试同一指令
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "light.livingroom", "on": True,
                                      "reason": "开灯"}}]},
            {"content": "灯已确认打开。"},
        ],
        "expect": {"applied_count": 1, "replayed": 1, "reconciled": 1,
                   "device_on": True},
    },
    {
        "name": "transient_then_breaker",
        "desc": "设备持续瞬时失败，模型重试 2 次后第 3 次触发熔断降级",
        "inject": {"fail_rate": 1.0},
        "offline": [],
        "turns": [
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "light.livingroom", "on": True,
                                      "reason": "开灯"}}]},
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "light.livingroom", "on": True,
                                      "reason": "开灯"}}]},
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "light.livingroom", "on": True,
                                      "reason": "开灯"}}]},
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "light.livingroom", "on": True,
                                      "reason": "开灯"}}]},
            {"content": "不应到达这一轮"},
        ],
        "expect": {"applied_count": 0, "attempt_count": 3, "fallback": True,
                   "retries_used": 3},
    },
    {
        "name": "whitelist_violation",
        "desc": "模型尝试控制白名单外的设备（模拟越权/幻觉），白名单先于一切",
        "inject": {},
        "offline": [],
        "turns": [
            {"tool_calls": [{"name": "set_switch",
                             "args": {"device_id": "door.front", "on": True,
                                      "reason": "用户说开门"}}]},
            {"content": "门锁不在可控范围内，已拒绝操作。"},
        ],
        "expect": {"applied_count": 0, "attempt_count": 0,
                   "last_error": "unknown_device", "last_retryable": False},
    },
]

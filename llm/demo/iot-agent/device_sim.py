# -*- coding: utf-8 -*-
"""
可注入故障的假设备层（测试脚手架）
==================================
替代 iot_agent.py 里的 DEVICES 内存模拟，提供四类可编程故障：

  latency_ms        每次下发前的人为延迟（测超时路径）
  fail_rate         瞬时失败概率，失败=未执行，返回 transient（测限频/抖动重试）
  ack_loss_rate     已执行但回执丢失的概率（测幂等回放/对账，幂等的核心场景）
  crash_after_apply 执行成功后进程崩溃 —— 制造"结果未知"状态（测任务恢复）

关键设计：sim 自己维护 state（设备的物理真实状态），与系统认知
（DEVICES 里的 on 字段）分离。回执丢失 = 物理已执行但系统不知道，
对账（reconcile）就是拿 sim.state 和系统认知做比对。
"""
import random
import time


class FaultyDeviceSim:

    def __init__(self, latency_ms=0, fail_rate=0.0, ack_loss_rate=0.0,
                 crash_after_apply=False, seed=42):
        self.latency_ms = latency_ms
        self.fail_rate = fail_rate
        self.ack_loss_rate = ack_loss_rate
        self.crash_after_apply = crash_after_apply
        self.rng = random.Random(seed)
        self.state = {}          # device_id -> 物理真实状态（True/False）
        # —— 核心断言指标 ——
        self.applied_count = 0   # 真实执行次数（幂等的目标就是让它 = 1）
        self.attempt_count = 0   # 尝试次数（含未执行的失败尝试）

    def reset(self, **overrides):
        """用例之间清场；可同时覆盖注入参数。"""
        self.__init__(seed=self.rng.randrange(1 << 30), **{
            "latency_ms": self.latency_ms,
            "fail_rate": self.fail_rate,
            "ack_loss_rate": self.ack_loss_rate,
            "crash_after_apply": self.crash_after_apply,
            **overrides,
        })

    def apply(self, device_id: str, on: bool) -> dict:
        """模拟一次真实下发。返回 {delivered, acked, error}。

        注意失败语义的差别：
          fail_rate    -> 指令没到设备，什么都没发生（可安全重试）
          ack_loss     -> 设备已执行，但回执丢了（盲目重试 = 重复执行）
          crash        -> 已执行，进程死了，结果未知（重启后靠对账恢复）
        """
        self.attempt_count += 1
        if self.latency_ms:
            time.sleep(self.latency_ms / 1000.0)

        if self.rng.random() < self.fail_rate:
            return {"delivered": False, "acked": False, "error": "transient"}

        # 从这里往后：设备已经执行了，物理状态已改变
        self.applied_count += 1
        self.state[device_id] = on

        if self.crash_after_apply:
            raise RuntimeError("simulated crash after apply (outcome unknown)")

        if self.rng.random() < self.ack_loss_rate:
            return {"delivered": True, "acked": False, "error": "ack_lost"}

        return {"delivered": True, "acked": True, "error": None}

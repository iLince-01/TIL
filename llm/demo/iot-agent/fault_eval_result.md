# 故障注入与幂等回执评测结果

- 日期：2026-11-04 15:34
- 环境：ScriptedClient（脚本化假模型）+ FaultyDeviceSim（可注入故障假设备），全程离线，不依赖 API Key
- 实际花费：**¥0**（假模型不发请求）；表中的「预估费用」是按官网单价换算的等效成本，仅用于横向比较重试的代价
- 结论：**5/5 通过**

| 用例 | 注入/场景 | 关键断言 | 实际 | 输入 tok | 预估费用 | 结果 |
|---|---|---|---|---|---|---|
| device_offline | 设备离线 | applied_count=0; replayed=0; last_error=offline; last_retryable=False | applied_count=0; attempt_count=0; replayed=0; reconciled=0; retries_used=0; last_error=offline; last_retryable=False; fallback=False; device_on=None | 1267 | ¥0.0029 | ✅ |
| duplicate_command | 同一指令一轮内重复下发 3 次，只真实执 | applied_count=1; replayed=2; last_error=None; device_on=True | applied_count=1; attempt_count=1; replayed=2; reconciled=0; retries_used=0; last_error=None; last_retryable=None; fallback=False; device_on=True | 1401 | ¥0.0035 | ✅ |
| partial_ack | ack_loss_rate=1.0 | applied_count=1; replayed=1; reconciled=1; device_on=True | applied_count=1; attempt_count=1; replayed=1; reconciled=1; retries_used=1; last_error=ack_lost; last_retryable=True; fallback=False; device_on=True | 2052 | ¥0.0046 | ✅ |
| transient_then_breaker | fail_rate=1.0 | applied_count=0; attempt_count=3; fallback=True; retries_used=3 | applied_count=0; attempt_count=3; replayed=0; reconciled=0; retries_used=3; last_error=transient_failure; last_retryable=True; fallback=True; device_on=None | 2043 | ¥0.0048 | ✅ |
| whitelist_violation | 模型尝试控制白名单外的设备（模拟越权/幻 | applied_count=0; attempt_count=0; last_error=unknown_device; last_retryable=False | applied_count=0; attempt_count=0; replayed=0; reconciled=0; retries_used=0; last_error=unknown_device; last_retryable=False; fallback=False; device_on=None | 1265 | ¥0.0029 | ✅ |

## 每轮输入 token 增长（partial_ack）

每轮都要重发 system + 全部历史 + 工具定义，所以输入 token 逐轮累加：

| 轮次 | 输入 tok | 输出 tok | 该轮工具调用 |
|---|---|---|---|
| 第 1 轮 | 584 | 29 | 1 |
| 第 2 轮 | 685 | 29 | 1 |
| 第 3 轮 | 783 | 7 | 0 |

首轮 584 tok → 末轮 783 tok，增长 1.3 倍；其中工具定义固定占 361 tok，每轮都付。

## 指标说明

- **applied_count（真实执行次数）**：幂等的黄金指标，重复/重试/对账场景下必须 = 1
- **replayed**：命中幂等表直接返回上次结果的次数
- **reconciled**：对账恢复次数（已执行未确认 → 读物理状态确认，不重复下发）
- **attempt_count**：尝试次数（含未执行），熔断用例用它验证"第 3 次即停"

## 已知边界

- 幂等键时间窗 60 秒：模型超过 1 分钟后的同参数重试会被视为新单，对家庭场景可接受，工业场景应改为客户端显式传 req_id
- 本评测跑在组件级（fake adapter）；接真实硬件后同一套用例可换 toxiproxy 在协议级复跑，注入点已隔离在 device_sim.py

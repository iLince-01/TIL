# 基于 DeepSeek API 的 IoT 小 Agent

一个约 250 行的单文件 Agent：自然语言 → 读传感器 → 控制设备，带多层安全护栏。

## 文件

| 文件 | 作用 |
|---|---|
| `iot_agent.py` | 主程序：设备层 + 工具定义 + Agent 循环 + 安全策略 |
| `selftest.py` | 离线自测（假客户端回放），不消耗 API、不需要硬件 |
| `requirements.txt` | 依赖 |

## 快速开始

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"
python iot_agent.py "温室现在什么情况？土太干了就浇水"
```

默认 **干跑模式**（`DRY_RUN=1`），只打印"会执行什么"，不真正下发控制。确认链路正常后：

```powershell
$env:DRY_RUN = "0"
python iot_agent.py "把客厅灯打开"
```

离线验证逻辑（推荐先跑这个）：

```powershell
python selftest.py
```

## API 要点（2026-10 现状）

- `base_url = https://api.deepseek.com`
- 当前模型：`deepseek-flash`（V4.1 Flash，便宜快）、`deepseek-v4-pro`（更强）
- 旧的 `deepseek-chat` / `deepseek-reasoner` 已于 **2026-07-24 弃用**
- 两个模型都支持 `tools`（tool_calls）
- 代码里用 `extra_body={"thinking":{"type":"disabled"}}` 关闭思考模式，控制类场景延迟更低
- **坑**：开启思考模式且带 `tools` 时，`reasoning_content` 必须原样回传给下一次请求，否则 400。本代码用 `msg.model_dump()` 整条回填来规避

## 安全护栏（重点）

大模型直接控硬件，必须有"模型之外"的约束，且这些检查**全部在代码里做，不依赖提示词**：

| 护栏 | 实现 | 防什么 |
|---|---|---|
| 设备白名单 | `CONTROL_ALLOWLIST` | 模型编造设备 id 或越权操作 |
| 干跑默认开启 | `DRY_RUN=1` | 上线前误动作 |
| 高风险设备开关 | `ALLOW_HIGH_RISK=0` | 水泵/加热器等危险设备被误开 |
| 操作限频 | `MIN_INTERVAL=3` 秒 | 模型反复开关导致设备抖动 |
| 在线校验 | `dev["online"]` | 对离线设备发指令 |
| 操作理由 | `reason` 必填 | 形成可追溯的人可读依据 |
| 审计日志 | `audit.jsonl` | 事后追责与回放 |
| 轮数上限 | `max_rounds=6` | 死循环烧 token |

## 接真实硬件

只需替换 `iot_agent.py` 里的两个函数：

```python
def _real_switch(device_id: str, on: bool):
    import paho.mqtt.publish as publish
    publish.single(f"home/{device_id}/set", "ON" if on else "OFF",
                   hostname=os.getenv("MQTT_HOST", "localhost"))

def read_sensor(device_id: str) -> str:
    # 改成读 MQTT 缓存 / Modbus 寄存器 / 厂商 HTTP API
    ...
```

设备清单也可以从 `DEVICES` 字典改成从数据库/配置文件加载。

## 成本参考

`deepseek-flash` 输入约 $0.15/百万 tokens（缓存未命中、非高峰），一次带 3-4 轮工具调用的对话大约几千 tokens，**单次成本在厘级**。IoT 场景真正的成本瓶颈通常是延迟，不是钱——所以关思考模式、工具数控制在 5-8 个以内。

## 已知限制

- 设备状态在内存里，进程重启即丢；生产环境要落到 MQTT retained 消息或数据库
- 没有并发控制：多用户同时下达指令时，需要加设备级锁
- 没有权限体系：个人场景够用，多人/商用要加用户级白名单

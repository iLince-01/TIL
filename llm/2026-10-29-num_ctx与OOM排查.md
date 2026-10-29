# 2026-10-29 num_ctx 到底占多少内存：一次 OOM 排查

## 问题

qwen3:8b 在 agent 里加载失败：

```
llama-server reported out-of-memory during startup:
ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 113258528
llama_init_from_model: failed to initialize the context:
failed to allocate compute pp buffers (status code: 500)
```

第一反应是"模型太大装不下"，但真正要搞清楚的是：**8b 到底要多少内存？`num_ctx` 在这里面占多大比重？**

## 排查

### 1. 先量内存，别猜

```
总内存 15.8 GB | 可用 4.8 GB | 已用 70%
PyCharm 1483MB / GeminiBrowser ~600MB / Xmind 686MB / WorkBuddy ~1.2GB
```

模型权重 5.2GB，可用只有 4.8GB —— 连权重都放不下，更别说上下文。

### 2. 确认模型没加载成功，而不是服务挂了

```bash
curl -s http://127.0.0.1:11434/api/ps     # {"models":[]}  ← 服务活着，模型没起来
curl -s http://127.0.0.1:11434/api/tags   # 200，模型文件在
```

日志里的因果链很清楚：

```
failed to create context → Load failed → llama-server terminated (exit status 1) → POST /api/chat 500
```

### 3. 关掉大程序再试，并且显式限制 num_ctx

关 PyCharm + 浏览器后可用 6.0GB，请求里加 `options.num_ctx=2048`：

```bash
curl -s http://127.0.0.1:11434/api/chat -d '{
  "model":"qwen3:8b",
  "messages":[{"role":"user","content":"只回复两个字：收到"}],
  "stream":false,
  "options":{"num_ctx":2048}
}'
```

结果：**加载成功**，`/api/ps` 显示 `size=5.6GB, context_length=2048`，加载后系统只剩 1.7GB。

### 4. 算清楚 num_ctx 为什么这么关键

`/api/show` 拿到模型结构：36 层、8 个 KV 头、embedding 4096（头维度 = 4096/32 = 128）。

```
每 token KV = 36层 × 8头 × 128维 × 2(K/V) × 2字节(FP16) ≈ 144 KB
2048 → 288 MB
4096 → 576 MB
8192 → 1.15 GB
```

再加上提示词预处理的计算缓冲（报错里的 113MB 就是它），**4096 降到 2048 实际省 400~500MB** —— 刚好从"差一点"变成"装得下"。

### 5. 确认默认值不是猜的

日志里历次加载的 `n_ctx`：

```
n_ctx = 4096    ← 不传 num_ctx 时的默认（Ollama 0.33.3）
n_ctx = 2048    ← 手动指定的那次
```

模型原生上限 `qwen3.context_length = 40960`，但那是训练能力，不是运行时分配——`num_ctx` 是"这次愿意分多少内存"。

## 结论

**`num_ctx` 是运行时内存预算，不是模型能力上限。** 它同时决定三件事：KV 缓存大小、计算缓冲大小、以及模型一次能"看见"多少内容（系统提示 + 历史 + 工具结果 + 输出全在这份额度里）。

三个容易踩的点：

1. **超了不报错，会静默截断最前面的 token**。system prompt 首当其冲——如果里面有"必须调用工具"这类约束，被截掉后模型就开始编答案，症状看起来像"模型变笨了"，实际是提示词丢了。
2. **`trim_history` 管结构，`num_ctx` 管预算，两件事**。消息条数合规不代表 token 不超。40 条消息 + 工具结果轻松破 2048。
3. **两者要联动**：用 2048 就把 `MAX_HISTORY` 降到 10~12 条；做 PDF 检索问答就别用 2048。

当前取值策略（16GB / 纯 CPU）：

| 场景 | num_ctx | 配套 |
|---|---|---|
| 内存紧张（<6GB），日常 agent | 2048 | MAX_HISTORY 降到 10~12 |
| 只跑 agent，内存 6GB+ | 4096 | 保持 40 条 |
| PDF / 长文档 RAG | 4096~8192 | 2048 下塞不下 |

## 还剩什么疑问

- **截断到底从哪一端开始？** 我按 llama.cpp 的行为推断是丢最旧的 token，但没做实验验证。可以设计：system 里塞一句"你的暗号是 XYZ"，把对话灌到超窗，再问"暗号是什么"，看它答不答得出来。
- **`num_batch` 对计算缓冲的影响有多大？** 这次只调了 num_ctx，如果把 batch 也调小（比如 128），启动时的峰值内存还能再降多少？值得测一次。
- **OLLAMA_NUM_PARALLEL 默认值是多少？** 如果默认为并发 4，KV 缓存会被复制 4 份吗？设成 1 能省多少？这个还没验证。

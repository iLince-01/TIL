# TIL — Today I Learned

记录每天学到的东西。**不追求完整，追求连续。**

每天一条 markdown，哪怕只有三行。重点是连续。

## 目录

### LLM / Agent
- [2026-10-26 Ollama tool call：并行调用与消息协议](llm/2026-10-26-并行tool-call与消息协议.md)
- [2026-10-27 排查实录：环境变量、API 超时、依赖缺失](llm/2026-10-27-排查实录-环境变量与API超时.md)
- [2026-10-28 Agent 防循环设计：MAX_ROUNDS 与两道闸](llm/2026-10-28-Agent防循环设计.md)
- [2026-10-28 对话历史裁剪与消息配对](llm/2026-10-28-对话历史裁剪与消息配对.md)
- [2026-10-29 num_ctx 与 OOM 排查：上下文窗口占多少内存](llm/2026-10-29-num_ctx与OOM排查.md)
- [2026-10-29 httpx 代理穿透：本地请求为什么会走代理](llm/2026-10-29-httpx代理穿透排查.md)

### HarmonyOS Development

### Android OS Development

### ROS


## 写作约定

1. 文件名：`YYYY-MM-DD-主题.md`，放在对应分类目录下
2. 每篇包含三段：**问题 → 排查 → 结论**（或"学到什么 → 怎么验证 → 还剩什么疑问"）
3. 代码片段只贴关键行，整文件放仓库其他目录引用
4. 敏感信息（工作内容、公司代码、key）不进这个仓库
5. 展开成完整教程的内容单独发掘金，这里放链接

## 常用命令

```bash
git add . && git commit -m "TIL 2026-10-27: 排查OpenWeather超时，换Open-Meteo"
git push
```

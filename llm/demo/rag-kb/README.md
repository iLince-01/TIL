# RAG 知识库最小闭环（纯本地、零重依赖）

Ollama + 自实现 BM25 + numpy 向量库，数据不出本机，CPU 可跑。
对应 TIL：`TIL/2026-11-16-RAG全链路.md`。

**依赖只有 PyMuPDF**（你机器上已装）。不装 Chroma、不装 LangChain、不装 jieba——
分词用「单字 + 二元组」，向量检索用 numpy 全量余弦，万级 chunk 完全够用。

---

## 架构

```
┌──────────── 离线建库（run_build.py，一次/文档变更时） ────────────┐
│                                                                  │
│  data/  ──► step1_parse ──► step2_chunk ──► step3_index          │
│  原始文档     解析 + 清洗      父子切分        向量化             │
│            PyMuPDF/md/docx   父1500 / 子500    Ollama embedding   │
│                                  │                    │           │
│                                  ▼                    ▼           │
│                        store/docstore.json    store/vectors.npy   │
│                        （父块，生成用）        （子块，检索用）    │
└──────────────────────────────────────────────────────────────────┘

┌──────────── 在线问答（step5_chat.py，每次提问） ─────────────────┐
│                                                                  │
│ 用户问题 ──► 有历史？ ─是─► Condense Question（LLM 改写成独立问题）│
│                │否                  │                             │
│                └────────┬───────────┘                             │
│                         ▼                                         │
│            混合检索：向量 Top10  +  BM25 Top10                    │
│                         ▼                                         │
│                  RRF 排名融合（k=60）                             │
│                         ▼                                         │
│              子块命中 → parent_id 回填父块 Top5                   │
│                         ▼                                         │
│          QA Prompt（三底线）+ 资料 → LLM 生成 → 答案 + 来源       │
│                         ▼                                         │
│              写回最近 k 轮记忆（只存问答，不存文档）              │
│                                                                  │
│  贯穿：每步写 store/rag_trace.jsonl（Langfuse 的本地替身）        │
└──────────────────────────────────────────────────────────────────┘
```

## 快速开始

```bash
cd rag-kb

# 0. 依赖：只需要 PyMuPDF（已装）。没有则 pip install pymupdf
# 1. 模型：你的机器已有 nomic-embed-text(274MB) + qwen2.5:7b，直接可用
ollama list

# 2. 放文档：data/ 下放 pdf / md / txt / docx
#    现在里面有一份示例文档，跑通后可删

# 3. 建库
python run_build.py              # 或 --rebuild 清空重建

# 4. 问答
python step5_chat.py             # 多轮 REPL（q 退出 / /clear 清记忆）
python step5_chat.py "切分重叠比例建议多少？"   # 单问

# 5. 评测
python eval_basic.py             # 首次会生成 eval/eval_set.jsonl 模板
```

想让中文检索更准，可换 embedding 模型（约 1.2GB）：

```bash
ollama pull bge-m3
EMBED_MODEL=bge-m3 python run_build.py --rebuild   # 换模型必须全量重建
```

---

## 各步骤注意事项（代码里都标了对应位置）

### Step 1 解析 —— 脏数据决定上限
| 注意事项 | 代码位置 |
|---|---|
| 解析阶段拿不到的信息，后面任何模型都补不回来 | `step1_parse.py` |
| 空白页/空文档直接丢弃 | `parse_pdf` 的 `if t:` |
| 页脚水印「第 x 页/共 y 页」在切分前清掉 | `_NOISE` 正则表 |
| **扫描件 PDF 解析为空，必须 OCR**（未内置，见「下一步」） | `[warn] 解析结果为空` |
| 字体编码缺失会产生乱码入库，抽查 `docs.jsonl` | `clean_text` 只能清一部分 |
| 多栏 PDF 会把左右栏串行拼接，需版面分析（进阶） | 待办 |

### Step 2 切分 —— 最容易做错的一步
| 注意事项 | 代码位置 |
|---|---|
| 只在句/段边界下刀，不硬截断句子 | `_SENT_SPLIT` + `_split_by_boundary` |
| 单句超长（表格行/代码）只能硬切，保留 overlap | `while len(s) > size` |
| overlap 取 10–20%：500 字块 → 80（16%） | `CHILD_OVERLAP` |
| 父子切分：子块检索、父块生成，靠 parent_id 映射 | `build_parents` |
| 来源与页码元数据是溯源唯一依据 | `docstore[pid]["pages"]` |
| 表格/代码建议单独处理并调小块长 | 待办 |
| 上下文增强：chunk 前拼章节标题（md 最好用） | 待办 |

### Step 3 索引 —— 向量空间规则
| 注意事项 | 代码位置 |
|---|---|
| **换 embedding 模型必须 `--rebuild`**，向量不通用 | `main(rebuild)` → `store.reset()` |
| query 与文档用同一模型、同一预处理（都不加前缀） | `embed_texts` 单一入口 |
| 写入时 L2 归一化，检索只做点积（快且等价余弦） | `vector_store._normalize` |
| 每批 16 条，CPU 上大批反而慢 | `BATCH` |

### Step 4 检索 —— 不要只做向量
| 注意事项 | 代码位置 |
|---|---|
| 向量漏专有名词/型号/编号，BM25 漏同义表达 → 必须混合 | `vector_search` + `bm25_search` |
| RRF 融合免调权重（k=60 业界默认） | `rrf_fuse` |
| 子块命中 → 父块去重回填 | `retrieve` 的 `seen` |
| 中文分词用「单字 + 二元组」，不依赖词典 | `tokenize` |

### Step 5 问答 —— Prompt 三底线 + 记忆规则
| 注意事项 | 代码位置 |
|---|---|
| 多轮追问必须先改写成独立问题，否则「那第二个呢」检索必废 | `CONDENSE_PROMPT` |
| 改写只输出问题本身，禁止解释（防止污染检索词） | prompt 末行 |
| QA 三底线：只依据资料 / 查不到就说查不到 / 标注来源 | `QA_PROMPT` |
| **只把答案写回记忆**，检索文档不入历史 | `history.append((q, reply))` |
| 记忆保留最近 k 轮，过长要摘要或截断 | `MEMORY_TURNS` |

### 观测与评测 —— 没有评测的 RAG 不可维护
| 注意事项 | 代码位置 |
|---|---|
| 每步写 trace：parse / chunk / index / rewrite / retrieve / answer | `common.trace` |
| 排障顺序：检索召回 → 改写是否偏移 → 最后才怀疑模型 | 读 `rag_trace.jsonl` |
| recall@5 是最粗的基线，先有数字再谈优化 | `eval_basic.py` |
| recall < 80% 先改切分和检索，别动 prompt | 评测输出提示 |

---

## 实测结果（2026-11-16，本机）

| 项 | 结果 |
|---|---|
| 示例文档（6 节，约 1.8k 字） | 1 父块 / 3 子块（101–498 字） |
| 建库耗时 | 3 条向量，约 2 秒（nomic-embed-text，CPU） |
| 单问耗时 | 约 20–40 秒（qwen2.5:7b，CPU，含加载） |
| 多轮改写 | 「那父块呢？」→「父块的切分重叠比例建议多少？」→ 命中正确父块 |
| recall@5 | 3/3 = 100%（3 条自测题，样本太小仅供参考） |

## 与你技术栈的衔接

- 检索就是一个「工具」：把 `step4_retrieve.retrieve()` 注册成 tool，直接接进 `agent_v5_sse.py`
- trace JSONL 字段（step/input/output/ts）与 Langfuse 对齐，以后换真 Langfuse 只改 `common.trace`
- 换 Chroma / FAISS 只改 `vector_store.py`，step3/step4 无需动

## 已知简化（按优先级）

1. **扫描件 OCR**：PaddleOCR / Tesseract，解析为空时会提示
2. **重排模型**：RRF 后加 cross-encoder 重排，Top5 质量提升明显
3. **表格/代码特殊切分**：先单独放目录并调小 `CHILD_SIZE`
4. **上下文增强**：md 按 `#` 标题注入到 chunk 头部
5. **多栏/版式分析**：PyMuPDF 的 `blocks` 或版面分析模型

## 常见坑速查

| 症状 | 原因 | 处理 |
|---|---|---|
| 答案驴唇不对马嘴 | 换过 embedding 没重建 | `python run_build.py --rebuild` |
| Ollama 超时 / 内存爆 | 7b 模型 + 可用内存少 | `LLM_MODEL=qwen2.5:3b python step5_chat.py` |
| 专有名词搜不到 | 只有向量、没有 BM25 | 确认 `bm25_search` 有结果（看 trace） |
| 追问答非所问 | 没走改写（首轮无历史是正常的） | 看 trace 里有没有 `rewrite` |
| 答案里没有来源 | QA prompt 被改过 | 恢复三底线模板 |

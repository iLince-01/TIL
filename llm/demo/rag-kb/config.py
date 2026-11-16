# -*- coding: utf-8 -*-
"""全局配置：所有步骤共用。改模型/参数只改这里。"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")          # 原始文档放这里
STORE_DIR = os.path.join(BASE_DIR, "store")        # 中间产物与索引
DOCSTORE_PATH = os.path.join(STORE_DIR, "docstore.json")   # 父块仓库
CHUNKS_PATH = os.path.join(STORE_DIR, "chunks.jsonl")      # 子块（检索粒度）
TRACE_PATH = os.path.join(STORE_DIR, "rag_trace.jsonl")    # 观测日志（Langfuse 的本地替身）

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

# Embedding：换模型必须 --rebuild 全量重建（不同模型向量空间不通用！）
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")  # 本机已装(274MB)；中文效果更好可换 bge-m3
# LLM：16GB 内存建议 7b q4；更快可用 3b
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:7b")

# ---- 切分参数（子块检索 / 父块生成）----
CHILD_SIZE = 500      # 子块目标字符数（中文）
CHILD_OVERLAP = 80    # 相邻子块重叠字符（约 10-20%）
PARENT_SIZE = 1500    # 父块目标字符数

# ---- 检索参数 ----
TOPK_VECTOR = 10      # 向量召回数
TOPK_BM25 = 10        # 关键词召回数
RRF_K = 60            # RRF 融合常数（业界默认）
TOPK_FINAL = 5        # 最终送入上下文的父块数

MEMORY_TURNS = 5      # 对话记忆保留轮数（只存 answer，不存检索文档）

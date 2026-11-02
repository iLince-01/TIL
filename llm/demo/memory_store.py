# -*- coding: utf-8 -*-
"""
长期记忆层：ChromaDB（向量库） + 本地 Ollama 嵌入模型
=====================================================
数据全部落在本机 memory_db/ 目录，零云端、零外传。

依赖：
    pip install chromadb  # 依赖python 3.12
    ollama pull nomic-embed-text      # 约 274MB，嵌入模型（不是聊天模型）

用法：
    store = MemoryStore()
    store.remember("上海天气怎么样", "上海今天晴，20°C")
    hits = store.recall("北京天气", k=3)     # -> [{"text":..., "distance":..., "ts":...}]

设计要点：
1. 嵌入走 Ollama 的 /api/embed（新接口），失败自动回退 /api/embeddings（旧接口）
2. HTTP 请求绕过系统代理（本机回环不该走代理，代理还会缓冲）
3. 同一条记忆用问题文本的哈希做 id，重复提问只更新不新增
4. 所有异常都收敛成 MemoryError 之外的可读提示，调用方可以降级为"无记忆模式"

脚本执行：D:\ai-agent\.venv312\Scripts\python.exe D:\ai-agent\agent_v6_memory.py
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request


def _default_db_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_db")


def _ollama_base() -> str:
    """客户端目标地址：0.0.0.0 是服务端监听地址，不能当客户端目标。"""
    raw = (os.getenv("OLLAMA_HOST") or "").strip()
    if not raw:
        return "http://127.0.0.1:11434"
    if raw.startswith("0.0.0.0"):
        raw = raw.replace("0.0.0.0", "127.0.0.1", 1)
    if "://" not in raw:
        raw = "http://" + raw
    return raw.rstrip("/")


class OllamaEmbedding:
    """Chroma 用的嵌入函数：调本机 Ollama，不联网、不下载模型。"""

    def __init__(self, model: str = None, host: str = None, timeout: int = 30):
        self.model = model or os.getenv("EMBED_MODEL", "nomic-embed-text")
        self.host = (host or _ollama_base()).rstrip("/")
        self.timeout = timeout
        # 只挂空 ProxyHandler = 明确不走任何代理
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.host + path, data=data,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with self._opener.open(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def embed_one(self, text: str) -> list:
        # 新接口：{"model":..., "input": "..."} -> {"embeddings": [[...]]}
        try:
            res = self._post("/api/embed", {"model": self.model, "input": text})
            vecs = res.get("embeddings") or []
            if vecs:
                return vecs[0]
        except urllib.error.HTTPError:
            pass  # 旧版 Ollama 没有 /api/embed，走下面的回退
        # 旧接口：{"model":..., "prompt": "..."} -> {"embedding": [...]}
        res = self._post("/api/embeddings", {"model": self.model, "prompt": text})
        return res["embedding"]

    def _embed_many(self, input):
        if isinstance(input, str):
            return [self.embed_one(input)]
        return [self.embed_one(t) for t in input]

    def __call__(self, input):  # chromadb 0.4.x 的签名
        return self._embed_many(input)

    def embed_documents(self, input):   # chromadb 1.x 写入路径
        return self._embed_many(input)

    def embed_query(self, input):       # chromadb 1.x 查询路径
        return self._embed_many(input)

    # ---- chromadb 1.x 的 EmbeddingFunction 协议（缺了会在建集合时 AttributeError） ----
    @staticmethod
    def name() -> str:
        return "ollama-embed"

    def get_config(self) -> dict:
        return {"model": self.model, "host": self.host}

    @classmethod
    def build_from_config(cls, config: dict):
        return cls(model=config.get("model"), host=config.get("host"))

    @staticmethod
    def validate_config(config: dict) -> None:
        return None

    def check(self) -> None:
        """自检：模型没拉取时给出可直接执行的提示。"""
        try:
            self.embed_one("测试")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise RuntimeError(
                    "嵌入模型 %s 不存在，请先执行：ollama pull %s" % (self.model, self.model)
                )
            raise RuntimeError("嵌入失败 HTTP %s：%s" % (e.code, e.reason))
        except Exception as e:
            raise RuntimeError("连不上 Ollama（%s）：%s" % (self.host, e))


class MemoryStore:
    """长期记忆：写入问答对，按语义检索。"""

    def __init__(self, path: str = None, collection: str = "long_term_memory",
                 embedder: OllamaEmbedding = None):
        try:
            import chromadb
        except ImportError:
            raise RuntimeError("未安装 chromadb，请执行：pip install chromadb")

        self.path = path or os.getenv("MEMORY_DIR") or _default_db_dir()
        self.embedder = embedder or OllamaEmbedding()
        self.embedder.check()          # 模型缺失时尽早报错，不要等到写入才发现

        os.makedirs(self.path, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.path)
        self.col = self.client.get_or_create_collection(
            name=collection,
            embedding_function=self.embedder,
            metadata={"hnsw:space": "cosine"},   # 余弦距离，取值 0~2
        )

    # ---------- 写 ----------
    @staticmethod
    def _mem_id(question: str) -> str:
        return hashlib.sha1(question.strip().encode("utf-8")).hexdigest()[:16]

    def remember(self, question: str, answer: str, session: str = "default") -> str:
        q, a = question.strip(), (answer or "").strip()
        if not q or not a:
            return ""
        doc = "问：%s\n答：%s" % (q, a)
        mid = self._mem_id(q)
        self.col.upsert(
            ids=[mid],
            documents=[doc],
            metadatas=[{
                "question": q,
                "answer": a[:2000],
                "session": session,
                "ts": int(time.time()),
            }],
        )
        return mid

    # ---------- 读 ----------
    def recall(self, query: str, k: int = 3, max_distance: float = 0.85) -> list:
        """返回与 query 语义最接近的记忆；距离超过阈值的丢弃。"""
        if not query.strip() or self.count() == 0:
            return []
        res = self.col.query(query_texts=[query], n_results=max(1, k))
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        hits = []
        for doc, meta, dist in zip(docs, metas, dists):
            if dist is not None and dist > max_distance:
                continue
            hits.append({"text": doc, "distance": round(float(dist), 4),
                         "ts": (meta or {}).get("ts", 0),
                         "question": (meta or {}).get("question", "")})
        return hits

    def count(self) -> int:
        try:
            return self.col.count()
        except Exception:
            return 0

    def recent(self, limit: int = 5) -> list:
        """按时间倒序取最近 N 条（chroma 的 get 不保证顺序，必须自己按 ts 排）。"""
        res = self.col.get(include=["documents", "metadatas"])
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        pairs = sorted(zip(docs, metas), key=lambda p: (p[1] or {}).get("ts", 0), reverse=True)
        return [{"text": d, "ts": (m or {}).get("ts", 0)} for d, m in pairs[:limit]]

    # ---------- 维护 ----------
    def clear(self) -> None:
        ids = self.col.get(include=[]).get("ids") or []
        if ids:
            self.col.delete(ids=ids)

    def stats(self) -> dict:
        return {"path": self.path, "count": self.count(),
                "embed_model": self.embedder.model, "host": self.embedder.host}

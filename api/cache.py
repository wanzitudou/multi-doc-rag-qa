"""查询向量缓存：把"重复问题"的编码成本降到查字典。

为什么只缓存单条文本：
- 检索时每次只编码 1 条 query（几十个字），是**完全相同**的字符串才命中，不存在"近似命中"的语义风险；
- 入库时编码的是一批片段（list），文本基本不复用，缓存只会白占内存 —— 所以 list 直接透传，不走缓存。

为什么值得做（实测，2026-12-10）：
- bge-small 在 CPU 上编码一条短 query 约 **17.8ms**（单线程）；旧库 78 片段 × 512 维的点积只有 **0.062ms**，
  换库后 17198 片段的点积约 **2.1~2.5ms** —— 无论哪个库，检索耗时的大头都在编码上；
- 同一句话再问一次，结果向量必然相同，没有不缓存的理由；
- 演示/面试现场会被反复问同样几个问题，命中率会很高。

缓存键是**编码前的原始文本**（含 query 前缀），不做归一化：
"电池能用多久" 和 "电池能用多久？" 是两个键 —— 宁可少命中，也不要让"看起来一样"的问题共用向量。
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np


class CachedEncoder:
    """包一层编码器：单条文本走 LRU 缓存，批量透传，其余属性原样代理。

    只实现 `.encode(...)` 与属性代理，就是为了能直接塞进 `rag.Index(model=...)`，
    不需要改 `rag_core` 的任何一行。
    """

    def __init__(self, model: Any, max_entries: int = 512) -> None:
        self.model = model
        self.max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.bypasses = 0          # 批量调用（入库）次数，用于说明"缓存没拖慢写路径"

    # ---------------- 编码 ----------------
    def encode(self, texts, normalize_embeddings: bool = True,
               show_progress_bar: bool = False, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)

        if len(texts) != 1:
            with self._lock:
                self.bypasses += 1
            return self.model.encode(texts, normalize_embeddings=normalize_embeddings,
                                     show_progress_bar=show_progress_bar, **kwargs)

        text = texts[0]
        with self._lock:
            cached = self._cache.get(text)
            if cached is not None:
                self._cache.move_to_end(text)
                self.hits += 1
                return np.array([cached], dtype=np.float32)
            self.misses += 1

        vector = self.model.encode(texts, normalize_embeddings=normalize_embeddings,
                                   show_progress_bar=show_progress_bar, **kwargs)
        with self._lock:
            self._cache[text] = np.asarray(vector[0], dtype=np.float32)
            self._cache.move_to_end(text)
            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)
        return np.asarray(vector, dtype=np.float32)

    # ---------------- 统计 ----------------
    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._cache),
                "capacity": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
                "batch_passthrough": self.bypasses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
            }

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    # ---------------- 代理 ----------------
    def __getattr__(self, name: str):
        """把 `.encode` 之外的属性（如 max_seq_length、device）原样转给真模型。"""
        return getattr(self.model, name)


@dataclass(frozen=True)
class CachedAnswer:
    """一条可复用的完整回答。`sources` 是已经组装好的对外结构，直接回给前端。"""

    text: str
    sources: list
    refused: bool


class AnswerCache:
    """整段回答缓存：同一问题 + 同一策略 + 同一知识库版本 → 直接回放。

    为什么能安全复用：
    - 键里带 **知识库版本**（片段数 + 登记表最后更新时间），上传/删除文档后版本变，旧答案自动失效；
    - 键里带**改写后的检索问题**（不是用户原话），所以"那它呢"这种追问必须和上下文一起命中才有意义；
    - 键里带策略 / top_k / 阈值：换参数就不复用，避免"改了配置还看到老答案"。

    为什么值得做：一次真实问答约 1.6~1.8 秒，其中 1.4 秒以上在等大模型。
    回放只要几十毫秒 —— 这是唯一能把端到端做到"快一个数量级"的手段。
    """

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(1, int(max_entries))
        self._cache: OrderedDict[str, CachedAnswer] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def make_key(question: str, strategy: str, top_k: int, min_score: float,
                 kb_version: str, config: str = "") -> str:
        """键必须覆盖"任何会改变答案的东西"。

        `config` 是运行时配置签名（模型 / 切块参数 / 是否 rerank / 生成模型）。
        少了它就会出现：打开 rerank 之后，**旧的非 rerank 答案还被回放**——
        这是不变量的真反例（详见 docs/不变量清单-2026-12-10.md 的 I6）。
        """
        raw = (f"{question}\x00{strategy}\x00{top_k}\x00{min_score:.4f}"
               f"\x00{kb_version}\x00{config}")
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> CachedAnswer | None:
        with self._lock:
            value = self._cache.get(key)
            if value is None:
                self.misses += 1
                return None
            self._cache.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: str, value: CachedAnswer) -> None:
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self.max_entries:
                self._cache.popitem(last=False)
                self.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    def stats(self) -> dict:
        with self._lock:
            total = self.hits + self.misses
            return {
                "entries": len(self._cache),
                "capacity": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / total, 3) if total else 0.0,
            }

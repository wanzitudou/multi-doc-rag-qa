# -*- coding: utf-8 -*-
"""检索策略层：把「纯向量 / 混合检索 / 可选 rerank」收成**一个入口**。

为什么需要这一层：
- 之前 hybrid 只活在 `eval_retrieval_v5.py` 的 if/else 里，API 和网页端用不到，
  等于"实验代码"，谈不上转正；
- 现在策略是运行时可选项（配置/请求参数），检索、拒答、引用来源的语义完全一致，
  换策略不会换一套边界行为。

三个策略的定位（数据见 README 第三阶段一节）：
- `vector`：默认。50 条评测 hit@1 82.5 / hit@5 100，MRR 0.890；
- `hybrid`：向量 + BM25 + RRF。在本语料上 hit@1 80 / hit@5 97.5，**略降**，
  保留为可选（型号、报错码这类字面匹配变多时才有价值）；
- `rerank`：LLM 重排 + 可答性判断。50 条能到 100/100/100，但每题约 950 token，
  默认关闭，按需开（`RERANK_ENABLED=1`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import rag_core as rag

Strategy = Literal["vector", "hybrid"]
STRATEGIES: tuple[str, ...] = ("vector", "hybrid")


@dataclass
class RetrievalResult:
    hits: list = field(default_factory=list)
    refused: bool = True
    strategy: str = "vector"
    reranked: bool = False
    answerable: bool | None = None
    rerank_reason: str = ""


class Retriever:
    """持有内存索引 + 可选的 BM25 索引，按策略检索。

    BM25 与向量索引必须**同源**：索引重建后要一起重建，否则 BM25 的片段顺序会和
    向量矩阵错位（这类错误不会报错，只会让结果莫名其妙地差）。
    """

    def __init__(
        self,
        index: rag.Index,
        strategy: str = "vector",
        *,
        vector_weight: float = 1.0,
        bm25_weight: float = 0.3,
        candidates: int = 30,
    ) -> None:
        self.index = index
        self.strategy = strategy if strategy in STRATEGIES else "vector"
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.candidates = candidates
        self._bm25 = None

    # ---------------- 索引 ----------------
    def rebuild(self, index: rag.Index) -> None:
        """换索引时调用：BM25 一并作废，下次用到再建（懒加载，vector 策略不付这份成本）。"""
        self.index = index
        self._bm25 = None

    @property
    def chunks(self) -> int:
        return len(self.index.chunks)

    def _bm25_index(self):
        if self._bm25 is None:
            import hybrid_retrieval as hybrid

            self._bm25 = hybrid.build_bm25(self.index.chunks)
        return self._bm25

    # ---------------- 检索 ----------------
    def search(
        self,
        question: str,
        top_k: int = 5,
        min_score: float = 0.0,
        strategy: str | None = None,
        rerank: Callable[[str, Sequence], object] | None = None,
    ) -> RetrievalResult:
        """执行检索。`rerank` 传入一个 (question, hits) -> RerankOutcome 的可调用对象。

        拒答判定始终基于"向量路 top-1 的余弦分"：三种策略共用同一条拒绝规则，
        否则换个策略拒答行为就变，测试和演示都会跟着飘。
        """
        name = (strategy or self.strategy)
        if name not in STRATEGIES:
            name = "vector"

        if name == "hybrid":
            import hybrid_retrieval as hybrid

            hits, refused = hybrid.search_hybrid(
                question,
                self.index,
                self._bm25_index(),
                top_k=top_k,
                candidates=self.candidates,
                min_score=min_score,
                vector_weight=self.vector_weight,
                bm25_weight=self.bm25_weight,
            )
        else:
            hits, refused = rag.search(question, self.index, top_k=top_k, min_score=min_score)

        result = RetrievalResult(hits=list(hits), refused=refused, strategy=name)
        if rerank is None or result.refused:
            return result

        outcome = rerank(question, result.hits)
        reranked_hits = getattr(outcome, "hits", None)
        if reranked_hits:
            result.hits = list(reranked_hits)[:top_k]
            result.reranked = True
        result.answerable = getattr(outcome, "answerable", None)
        result.rerank_reason = getattr(outcome, "reason", "") or ""
        # rerank 判定"资料不足"时也要拒答：这是 V5 里拒答 3/10 → 10/10 的那一步
        if result.answerable is False:
            result.refused = True
        return result

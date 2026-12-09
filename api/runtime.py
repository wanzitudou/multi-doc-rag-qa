"""运行时对象：把"编码器 + 向量库 + 登记表 + 检索器"绑在一起，供路由层使用。

为什么要一个 Runtime 而不是全局变量：
- 测试里可以把编码器换成假模型（不需要 95MB 权重、不需要 torch），
  把 LLM 换成假流式函数（不打真 API）；
- 生产里由 lifespan 建一次，进程内共享。

检索走 `retrieval.Retriever`（第三阶段的策略层）：策略可选 vector/hybrid，
rerank 由 `RERANK_ENABLED` 控制。索引更新只需 `retriever.rebuild()` 一次，
BM25 会跟着失效重建——它和向量矩阵必须同源，否则片段顺序会错位。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

import rag_core as rag
from retrieval import Retriever, RetrievalResult

from .ingest import Encoder
from .llm import stream_answer
from .memory import RewriteResult, rewrite_question
from .registry import Registry
from .settings import Settings
from .storage import VectorStore


@dataclass
class Runtime:
    settings: Settings
    encoder: Encoder
    store: VectorStore
    registry: Registry
    retriever: Retriever
    llm_stream: Callable = field(default=stream_answer)
    # 测试里替换成假的改写函数，避免打真 API
    rewriter: Callable = field(default=rewrite_question)

    # ---------------- 索引 ----------------
    def reload_index(self) -> None:
        self.retriever.rebuild(self.store.load_index(self.encoder))

    @property
    def index(self) -> rag.Index:
        return self.retriever.index

    @property
    def chunks(self) -> int:
        return self.retriever.chunks

    # ---------------- 检索 ----------------
    def search(
        self, question: str, top_k: int | None = None, strategy: str | None = None
    ) -> RetrievalResult:
        return self.retriever.search(
            question,
            top_k=top_k or self.settings.top_k,
            min_score=self.settings.min_score,
            strategy=strategy or self.settings.retrieval_strategy,
            rerank=self._rerank_hook() if self.settings.rerank_enabled else None,
        )

    def _rerank_hook(self):
        """把 llm_rerank 包成 (question, hits) -> RerankOutcome，并带上缓存路径。"""
        import llm_rerank

        def _do(question: str, hits: Sequence):
            return llm_rerank.rerank(
                question,
                list(hits),
                self.settings.api_key,
                model=self.settings.rerank_model,
                cache_path=str(self.settings.rerank_cache),
            )

        return _do

    # ---------------- 多轮记忆 ----------------
    async def rewrite(self, session_id: str, question: str) -> RewriteResult:
        """有历史时把追问改写成独立问题；没历史/关掉开关/出错都原样返回。"""
        if not self.settings.memory_enabled or session_id == "default":
            return RewriteResult(question, False, "未开启或无会话")
        history = await asyncio.to_thread(
            self.registry.history, session_id, self.settings.memory_turns
        )
        if not history:
            # 没有历史就没有指代可补，连改写函数都不必进（省一次调用、也省一次判断）
            return RewriteResult(question, False, "无历史")
        try:
            return await self.rewriter(
                question,
                history,
                self.settings.api_key,
                self.settings.llm_model,
                self.settings.llm_base_url,
                self.settings.memory_turns,
            )
        except Exception:                 # 改写只是"锦上添花"，任何异常都不该让请求失败
            return RewriteResult(question, False, "改写异常，回退原问题")

    @staticmethod
    def sources(hits: Sequence) -> list[dict]:
        """转成对外的引用结构：编号从 1 开始，与 Prompt 里的 [1][2] 严格对应。"""
        return [
            {
                "n": i + 1,
                "source": hit.chunk.source,
                "index": hit.chunk.index,
                "score": round(hit.score, 4),
                "text": hit.chunk.text[:120].replace("\n", " "),
            }
            for i, hit in enumerate(hits)
        ]


def build_runtime(settings: Settings) -> Runtime:
    """生产路径：加载真模型（严格模式，加载失败直接报错而不是悄悄用英文兜底）。"""
    model = rag.load_model(strict=True)
    store = VectorStore(settings.chroma_dir, collection=settings.collection)
    registry = Registry(settings.db_path)

    from .ingest import bootstrap_knowledge_dir

    bootstrap_knowledge_dir(settings.knowledge_dir, store, registry, model)

    retriever = Retriever(store.load_index(model), strategy=settings.retrieval_strategy)
    return Runtime(
        settings=settings,
        encoder=model,
        store=store,
        registry=registry,
        retriever=retriever,
    )


def empty_index(model) -> rag.Index:
    return rag.Index(model=model, chunks=[], embeddings=np.zeros((0, 1), dtype=np.float32))

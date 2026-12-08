"""运行时对象：把"编码器 + 向量库 + 登记表 + 内存索引"绑在一起，供路由层使用。

为什么要一个 Runtime 而不是全局变量：
- 测试里可以把编码器换成假模型（不需要 95MB 权重、不需要 torch），
  把 LLM 换成假流式函数（不打真 API）；
- 生产里由 lifespan 建一次，进程内共享。

索引的更新策略：写入/删除后调用 `reload_index()` 从 Chroma 重新读回内存矩阵。
78 个片段重读一次是毫秒级；等文档到万级再考虑"增量更新内存矩阵"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

import rag_core as rag

from .ingest import Encoder
from .llm import stream_answer
from .registry import Registry
from .settings import Settings
from .storage import VectorStore


@dataclass
class Runtime:
    settings: Settings
    encoder: Encoder
    store: VectorStore
    registry: Registry
    index: rag.Index
    llm_stream: Callable = field(default=stream_answer)

    # ---------------- 索引 ----------------
    def reload_index(self) -> None:
        self.index = self.store.load_index(self.encoder)

    @property
    def chunks(self) -> int:
        return len(self.index.chunks)

    # ---------------- 检索 ----------------
    def search(self, question: str, top_k: int | None = None) -> tuple[list[rag.Hit], bool]:
        k = top_k or self.settings.top_k
        return rag.search(question, self.index, top_k=k, min_score=self.settings.min_score)

    @staticmethod
    def sources(hits: Sequence[rag.Hit]) -> list[dict]:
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

    return Runtime(
        settings=settings,
        encoder=model,
        store=store,
        registry=registry,
        index=store.load_index(model),
    )


def empty_index(model) -> rag.Index:
    return rag.Index(model=model, chunks=[], embeddings=np.zeros((0, 1), dtype=np.float32))

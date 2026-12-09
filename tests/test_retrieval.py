"""第三阶段：检索策略层（retrieval.py）的行为测试。

四个必须成立的约定：
1. `vector` 策略与 `rag_core.search` 完全一致（策略层不能偷偷改默认行为）；
2. `hybrid` 在"字面型号"上能召回向量容易漏掉的片段；
3. 索引重建后 BM25 必须跟着重建（否则片段错位，结果莫名变差且不报错）；
4. rerank 判定"资料不足"时，结果要变成拒答。
"""

from __future__ import annotations

import numpy as np
import pytest

import rag_core as rag
from retrieval import Retriever
from tests._fakes import FakeEncoder

CHUNKS = [
    rag.Chunk(text="电池标称续航 45 天，充满电约需 4.5 小时，支持过充保护。", source="手册.txt", index=0),
    rag.Chunk(text="IPX7 防水：可在一米深的水中浸泡 30 秒，不是防水溅。", source="手册.txt", index=1),
    rag.Chunk(text="刷头建议每 3 个月更换一次，机身会用黄灯提醒。", source="问答.txt", index=0),
]


def build_index(chunks=CHUNKS) -> rag.Index:
    encoder = FakeEncoder()
    embeddings = encoder.encode([c.text for c in chunks], normalize_embeddings=True)
    return rag.Index(model=encoder, chunks=list(chunks), embeddings=np.asarray(embeddings))


def test_vector_strategy_matches_rag_search():
    index = build_index()
    retriever = Retriever(index, strategy="vector")

    expected, expected_refused = rag.search("电池能用多久", index, top_k=3, min_score=0.0)
    result = retriever.search("电池能用多久", top_k=3, min_score=0.0)

    assert result.strategy == "vector"
    assert [h.chunk for h in result.hits] == [h.chunk for h in expected]
    assert [round(h.score, 6) for h in result.hits] == [round(h.score, 6) for h in expected]
    assert result.refused == expected_refused


def test_hybrid_recalls_literal_model_number():
    """型号/缩写这类"字面"查询，BM25 那条路应该把对应片段顶上来。"""
    retriever = Retriever(build_index(), strategy="hybrid")
    result = retriever.search("IPX7", top_k=2, min_score=0.0)

    assert result.strategy == "hybrid"
    assert result.hits[0].chunk.text.startswith("IPX7")
    assert result.refused is False


def test_bm25_is_rebuilt_when_index_changes():
    """先 hybrid 检索一次（BM25 建好），再换索引 —— 旧 BM25 不能继续被使用。"""
    retriever = Retriever(build_index(), strategy="hybrid")
    assert retriever.search("IPX7", top_k=3, min_score=0.0).hits

    new_chunks = [rag.Chunk(text="公司 2018 年成立于广州，主营口腔护理。", source="公司.txt", index=0)]
    retriever.rebuild(build_index(new_chunks))

    result = retriever.search("公司哪年成立", top_k=3, min_score=0.0)
    assert result.hits, "重建后应该还能检索到新片段"
    assert {h.chunk.source for h in result.hits} == {"公司.txt"}


def test_unknown_strategy_falls_back_to_vector():
    retriever = Retriever(build_index(), strategy="vector")
    result = retriever.search("电池能用多久", top_k=2, min_score=0.0, strategy="bogus")
    assert result.strategy == "vector"
    assert result.hits


def test_rerank_answerable_false_turns_into_refusal():
    retriever = Retriever(build_index(), strategy="vector")

    class Outcome:
        answerable = False
        reason = "资料里没有相关信息"
        hits = []

    result = retriever.search("今天天气怎么样", top_k=3, min_score=0.0,
                              rerank=lambda q, hits: Outcome())
    assert result.refused is True
    assert result.rerank_reason == "资料里没有相关信息"


def test_rerank_reorders_hits():
    retriever = Retriever(build_index(), strategy="vector")
    base = retriever.search("防水", top_k=3, min_score=0.0)
    assert len(base.hits) >= 2

    reversed_hits = list(reversed(base.hits))

    class Outcome:
        answerable = True
        reason = ""
        hits = reversed_hits

    result = retriever.search("防水", top_k=3, min_score=0.0,
                              rerank=lambda q, hits: Outcome())
    assert result.reranked is True
    assert [h.chunk for h in result.hits] == [h.chunk for h in reversed_hits]


def test_empty_index_refuses():
    encoder = FakeEncoder()
    index = rag.Index(model=encoder, chunks=[], embeddings=np.zeros((0, 1), dtype=np.float32))
    for strategy in ("vector", "hybrid"):
        result = Retriever(index, strategy=strategy).search("电池能用多久", min_score=0.4)
        assert result.refused is True
        assert result.hits == []

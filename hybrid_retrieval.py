# -*- coding: utf-8 -*-
"""V5 检索层：向量召回 + BM25 召回 + RRF 融合。

设计原则：
- 不替换 V4 的 `rag_core.search`，而是包一层，方便开关和对比；
- 向量负责"意思像"，BM25 负责"字面像"（型号、报错码、专有名词）；
- RRF 只看排名不看分数，避免余弦和 BM25 分数量纲不一致；
- 拒答仍然看"最高余弦分"，因为 RRF 分数没有绝对阈值意义。

用法：
    from hybrid_retrieval import build_bm25, search_hybrid
    bm25 = build_bm25(index.chunks)
    hits, refused = search_hybrid("IPX7 能泡水吗", index, bm25, top_k=5, min_score=0.40)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import jieba
from rank_bm25 import BM25Okapi

import rag_core as rag

_token_re = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """中文分词 + 英文/数字保留；去掉纯标点和空白。"""
    tokens: list[str] = []
    for token in jieba.lcut(text):
        token = token.strip().lower()
        if token and _token_re.fullmatch(token):
            tokens.append(token)
    return tokens


@dataclass(frozen=True)
class HybridHit:
    chunk: rag.Chunk
    rrf: float
    cosine: float
    bm25: float

    @property
    def score(self) -> float:
        """和 rag.Hit 保持同名，评测/拒答逻辑可以直接复用。"""
        return self.cosine


@dataclass
class BM25Index:
    chunks: list[rag.Chunk]
    bm25: BM25Okapi | None
    tokens: list[list[str]]


def build_bm25(chunks: list[rag.Chunk]) -> BM25Index:
    """建 BM25 索引。

    两个必须短路的边界（属性测试发现的）：
    - 空语料：BM25Okapi 会除零；
    - **非空但全部分不出词**（例如一份全是标点/表情的文档）：nd 为空，同样除零。
      这不是理论情况——用户真传一个符号表过来，hybrid 就会 500。
    两种情况都返回 `bm25=None`，`search_hybrid` 会退化成纯向量排序（拒答规则不变）。
    """
    if not chunks:
        return BM25Index(chunks=[], bm25=None, tokens=[])
    tokens = [tokenize(c.text) for c in chunks]
    if not any(tokens):
        return BM25Index(chunks=chunks, bm25=None, tokens=tokens)
    return BM25Index(chunks=chunks, bm25=BM25Okapi(tokens), tokens=tokens)


def _chunk_key(chunk: rag.Chunk) -> tuple[str, int]:
    """片段身份：文件名 + 文件内序号（唯一且跨进程稳定）。"""
    return (chunk.source, chunk.index)


def _vector_ranked(question: str, index: rag.Index, candidates: int) -> list[rag.Hit]:
    hits, _ = rag.search(question, index, top_k=candidates, min_score=0.0)
    return hits


def search_hybrid(
    question: str,
    index: rag.Index,
    bm25_index: BM25Index,
    top_k: int = 5,
    candidates: int = 30,
    rrf_k: int = 60,
    min_score: float = 0.0,
    vector_weight: float = 1.0,
    bm25_weight: float = 0.3,
) -> tuple[list[HybridHit], bool]:
    """向量 + BM25 双路召回，RRF 融合，返回 top_k。

    `min_score` 仍然作用在"最高余弦分"上；RRF 分数只用于排序。
    """
    if not index.chunks:
        return [], True

    vector_hits = _vector_ranked(question, index, candidates)
    if not vector_hits:
        return [], True

    # BM25 不可用（没有可用的词）时退化成纯向量排序：RRF 只剩向量那一路，
    # 顺序与 `rag.search` 一致，拒答也仍然看向量 top-1 —— 策略切换不该改变边界行为。
    bm25_available = bm25_index.bm25 is not None and len(bm25_index.chunks) == len(index.chunks)
    # 用 (文件名, 片段序号) 做身份键，而不是 id(chunk)：
    # id() 只在"同一个对象"下成立，索引重建（reload）后片段对象会换新，
    # 旧 BM25 索引里的 id 就对不上了 —— 那会静默丢召回，比报错更难查。
    cosine_by_key = {_chunk_key(h.chunk): h.score for h in vector_hits}

    bm25_order: list[int] = []
    bm25_scores: list[float] = []
    bm25_by_key: dict[tuple[str, int], float] = {}
    if bm25_available:
        query_tokens = tokenize(question)
        bm25_scores = list(bm25_index.bm25.get_scores(query_tokens))
        bm25_order = sorted(
            range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True
        )[:candidates]
        bm25_by_key = {
            _chunk_key(bm25_index.chunks[i]): float(bm25_scores[i]) for i in bm25_order
        }

    rrf: dict[tuple[str, int], float] = {}
    for rank, hit in enumerate(vector_hits, start=1):
        key = _chunk_key(hit.chunk)
        rrf[key] = rrf.get(key, 0.0) + vector_weight / (rrf_k + rank)
    for rank, idx in enumerate(bm25_order, start=1):
        if bm25_scores[idx] <= 0:
            continue
        key = _chunk_key(bm25_index.chunks[idx])
        rrf[key] = rrf.get(key, 0.0) + bm25_weight / (rrf_k + rank)

    ordered = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    chunk_by_key = {_chunk_key(c): c for c in index.chunks}
    hits = [
        HybridHit(
            chunk=chunk_by_key[key],
            rrf=score,
            cosine=cosine_by_key.get(key, 0.0),
            bm25=bm25_by_key.get(key, 0.0),
        )
        for key, score in ordered
        if key in chunk_by_key
    ]
    # 拒答要看"向量路 top-1 的余弦分"，而不是融合结果前 top_k 里的最大余弦分：
    # BM25 有可能把向量 top-1 挤出 top_k，那样拿剩余片段的最大分去比阈值，
    # 明明资料里有答案也会被判成"不可答"（误拒）。
    vector_top1_cosine = vector_hits[0].score if vector_hits else 0.0
    refused = bool(min_score > 0 and (not hits or vector_top1_cosine < min_score))
    return hits, refused

"""检索策略层的属性测试。

| 属性 | 对应的 bug |
|---|---|
| vector 策略与 `rag_core.search` 完全一致 | 策略层"顺手改了默认行为" |
| hybrid 的拒答与 vector 完全一致 | hybrid 用融合分数比阈值 → 把能答的判成不能答 |
| 索引重建后 hybrid 结果不变 | `id(chunk)` 当身份键 → 重建后 BM25 静默丢召回 |
| hybrid 结果只包含索引里的片段 | 重建后 id 对不上 → KeyError 或串片段 |
| 改写判定：无历史必 False、含指代词必 True、长问句必 False | 每次提问都去改写（多花 0.4~1.0s） |
| 分词结果非空、小写、无空白 | 分词把标点当 token，污染 BM25 |
| Chroma 距离换算回相似度且与 numpy 一致 | 距离/相似度方向搞反，阈值失效 |
"""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import rag_core as rag
from api.memory import REFERENTIAL, needs_rewrite
from hybrid_retrieval import build_bm25, search_hybrid, tokenize
from retrieval import Retriever
from tests._fakes import FakeEncoder

NO_FIXTURE = [HealthCheck.function_scoped_fixture]

chunk_text = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), max_codepoint=0x9FFF),
    min_size=1, max_size=80,
).filter(lambda s: s.strip() != "")
question_st = st.text(min_size=0, max_size=30)
floor_st = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


@st.composite
def chunk_lists(draw, min_size=1, max_size=8):
    texts = draw(st.lists(chunk_text, min_size=min_size, max_size=max_size))
    return [rag.Chunk(text=t, source="a.txt", index=i) for i, t in enumerate(texts)]


def build_index(chunks):
    encoder = FakeEncoder()
    embeddings = encoder.encode([c.text for c in chunks], normalize_embeddings=True)
    return rag.Index(model=encoder, chunks=list(chunks),
                     embeddings=np.asarray(embeddings, dtype=np.float32))


# ---------- 属性 1：策略层不改默认行为 ----------
@settings(max_examples=60, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists(), floor=floor_st)
def test_vector_strategy_is_identical_to_rag_search(question, chunks, floor):
    index = build_index(chunks)
    result = Retriever(index, strategy="vector").search(question, top_k=3, min_score=floor)
    expected, expected_refused = rag.search(question, index, top_k=3, min_score=floor)

    assert result.strategy == "vector"
    assert [h.chunk for h in result.hits] == [h.chunk for h in expected]
    assert result.refused == expected_refused


# ---------- 属性 2：拒答与策略无关 ----------
@settings(max_examples=60, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists())
def test_hybrid_refusal_equals_vector_refusal_at_the_boundary(question, chunks):
    """把阈值卡在"向量 top-1 分数"的上下各一点点，两种策略必须给出同样的拒答结果。

    为什么必须卡边界：当年的 bug 是"hybrid 用融合结果里的最高余弦去比阈值"，
    平时它和"向量 top-1"数值一样，测不出来；只有当 BM25 把向量 top-1 挤出结果时才会分叉。
    变异测试验证过：把实现改回旧写法，这条属性立刻红（top_k 较大的版本则测不出来）。
    """
    index = build_index(chunks)
    probe = Retriever(index, "vector").search(question, top_k=1, min_score=0.0)
    if not probe.hits:
        return

    boundary = probe.hits[0].score
    for floor in (max(0.0, boundary - 1e-6), boundary + 1e-6):
        vector = Retriever(index, "vector").search(question, top_k=1, min_score=floor)
        hybrid = Retriever(index, "hybrid").search(question, top_k=1, min_score=floor)
        assert hybrid.refused == vector.refused, (
            f"阈值 {floor:.6f}（top-1={boundary:.6f}）处两种策略拒答不一致"
        )


# ---------- 属性 3：重建后结果不变（身份键必须稳定） ----------
@settings(max_examples=50, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, texts=st.lists(chunk_text, min_size=1, max_size=6))
def test_hybrid_is_invariant_under_index_rebuild(question, texts):
    chunks_a = [rag.Chunk(text=t, source="a.txt", index=i) for i, t in enumerate(texts)]
    chunks_b = [rag.Chunk(text=t, source="a.txt", index=i) for i, t in enumerate(texts)]

    first = Retriever(build_index(chunks_a), "hybrid").search(question, top_k=3, min_score=0.0)
    second = Retriever(build_index(chunks_b), "hybrid").search(question, top_k=3, min_score=0.0)

    assert [(h.chunk.source, h.chunk.index) for h in first.hits] == \
           [(h.chunk.source, h.chunk.index) for h in second.hits]
    assert [round(h.rrf, 9) for h in first.hits] == [round(h.rrf, 9) for h in second.hits]


# ---------- 属性 4：结果只来自当前索引 ----------
@settings(max_examples=50, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists())
def test_hybrid_hits_all_come_from_index(question, chunks):
    index = build_index(chunks)
    retriever = Retriever(index, "hybrid")
    result = retriever.search(question, top_k=5, min_score=0.0)
    allowed = {(c.source, c.index) for c in chunks}

    assert all((h.chunk.source, h.chunk.index) in allowed for h in result.hits)


# ---------- 属性 5：空索引在任何策略下都拒答 ----------
@settings(max_examples=20, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, strategy=st.sampled_from(["vector", "hybrid", "不存在的策略"]))
def test_empty_index_refuses_everywhere(question, strategy):
    encoder = FakeEncoder()
    index = rag.Index(model=encoder, chunks=[], embeddings=np.zeros((0, 1), dtype=np.float32))
    result = Retriever(index, strategy).search(question, top_k=3, min_score=0.4)

    assert result.refused is True
    assert result.hits == []


# ---------- 属性 6：改写判定 ----------
@settings(max_examples=80, deadline=None)
@given(question=question_st, history=st.lists(st.dictionaries(
    keys=st.sampled_from(["question", "answer"]),
    values=st.text(max_size=20), max_size=2), max_size=3))
def test_needs_rewrite_properties(question, history):
    result = needs_rewrite(question, history)

    if not history:
        assert result is False, "没有历史就没有指代可补"
    elif any(word in question for word in REFERENTIAL):
        assert result is True, "含指代词必须改写"
    elif len(question.strip()) > 4:
        assert result is False, "自足的长问句不该花一次调用去改写"

    assert result is needs_rewrite(question, history), "判定必须是确定性的"


# ---------- 属性 7：分词 ----------
@settings(max_examples=80, deadline=None)
@given(text=st.text(max_size=60))
def test_tokenize_is_clean(text):
    tokens = tokenize(text)

    assert isinstance(tokens, list)
    assert all(t == t.strip().lower() and t for t in tokens), "不能有空 token 或大写残留"
    assert all(not t.isspace() for t in tokens)


# ---------- 属性 8：Chroma 距离换算 ----------
@settings(max_examples=15, deadline=None, suppress_health_check=NO_FIXTURE)
@given(texts=st.lists(st.text(min_size=2, max_size=60).filter(lambda s: s.strip() != ""),
                      min_size=2, max_size=6))
def test_chroma_query_returns_similarity_and_matches_numpy(tmp_path_factory, texts):
    """Chroma 的 cosine 空间返回距离；适配层必须换回相似度，否则阈值方向全反。"""
    from api.storage import VectorStore

    encoder = FakeEncoder()
    chunks = [rag.Chunk(text=t, source="a.txt", index=i) for i, t in enumerate(texts)]
    embeddings = encoder.encode(texts, normalize_embeddings=True)

    path = tmp_path_factory.mktemp("chroma")
    store = VectorStore(path, collection="prop")
    store.upsert(chunks, embeddings, fingerprint="f", doc_id="d")

    query = encoder.encode([texts[0]], normalize_embeddings=True)[0]
    nearest = store.query(query, top_k=1)[0]
    numpy_scores = embeddings @ query
    numpy_max = float(numpy_scores.max())
    tied = {i for i, v in enumerate(numpy_scores) if abs(float(v) - numpy_max) < 1e-4}

    # 注意：不能断言"ANN top-1 的下标等于 argmax"——两段文本完全相同时分数并列，
    # 谁排第一都是对的（属性测试实测抓到过这个假失败）。正确的属性是"分数达到最大值"。
    assert nearest["index"] in tied, f"ANN top-1 必须是并列最高分之一：{nearest}"
    assert abs(nearest["score"] - numpy_max) < 1e-4

    # 假编码器对"没有二元组的文本"会给出零向量，余弦无定义（Chroma 返回距离 1 → 相似度 0）。
    # 真实模型不会产生零向量，所以这条只在向量非零时断言"自己查自己 ≈ 1"。
    if float(np.linalg.norm(query)) > 1e-6:
        assert nearest["score"] > 0.99, "同一段文本的相似度应接近 1（距离接近 0）"


# ---------- 属性 9：未知策略回退 ----------
@settings(max_examples=30, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists(), bogus=st.text(max_size=8))
def test_unknown_strategy_falls_back_to_vector(question, chunks, bogus):
    index = build_index(chunks)
    retriever = Retriever(index, strategy="vector")
    result = retriever.search(question, top_k=3, min_score=0.0, strategy=bogus)

    assert result.strategy == "vector"
    assert len(result.hits) <= 3


# ---------- 属性 10：BM25 空语料不除零 ----------
def test_bm25_on_empty_corpus_is_safe():
    """BM25Okapi 对空语料会除零；必须先短路成空索引。"""
    index = build_bm25([])
    assert index.bm25 is None
    hits, refused = search_hybrid("随便什么", rag.Index(
        model=FakeEncoder(), chunks=[], embeddings=np.zeros((0, 1), dtype=np.float32)
    ), index, top_k=3, min_score=0.4)
    assert hits == [] and refused is True

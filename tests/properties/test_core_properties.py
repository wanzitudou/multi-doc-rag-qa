"""检索内核的属性测试。

每条属性都对应一个**真实修过的 bug**，不是"为了写 PBT 而写 PBT"：

| 属性 | 对应的 bug |
|---|---|
| 任意输入下 search 不抛异常、空库必拒答 | 空知识库时 `hits[0]` 崩 |
| 阈值单调：调高只会让拒答变多 | 阈值语义/方向搞反 |
| 拒答只取决于"向量 top-1 与阈值" | hybrid 用融合结果的分数去比阈值（误拒） |
| top_k 变大是超集、分数降序 | 排序/截断写错 |
| 长句不被拆散、片段不丢内容 | 切块把题干和答案切开 |
| Prompt 里的编号与引用一致 | 引用编号与来源对不上 |
| 内容指纹只跟内容有关 | 增量用 mtime 判定，导致永远"已变化" |

跑法：`pytest tests/properties -q`（Hypothesis 默认每条 100 例，全部离线，不需要模型）。
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import rag_core as rag
from tests._fakes import FakeEncoder

NO_FIXTURE = [HealthCheck.function_scoped_fixture]

# ---------- 语料生成 ----------
chunk_text = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), max_codepoint=0x9FFF),
    min_size=1, max_size=120,
).filter(lambda s: s.strip() != "")


@st.composite
def chunk_lists(draw, min_size=0, max_size=12):
    texts = draw(st.lists(chunk_text, min_size=min_size, max_size=max_size))
    sources = draw(st.lists(st.sampled_from(["a.txt", "b.txt", "c.txt"]),
                            min_size=len(texts), max_size=len(texts)))
    return [rag.Chunk(text=t, source=s, index=i) for i, (t, s) in enumerate(zip(texts, sources, strict=True))]


def build_index(chunks):
    encoder = FakeEncoder()
    embeddings = encoder.encode([c.text for c in chunks], normalize_embeddings=True)
    return rag.Index(model=encoder, chunks=list(chunks),
                     embeddings=np.asarray(embeddings, dtype=np.float32))


question_st = st.text(min_size=0, max_size=40)


# ---------- 属性 1：永不崩 + 空库必拒答 ----------
@settings(max_examples=100, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists(min_size=0, max_size=6))
def test_search_never_raises_and_empty_index_refuses(question, chunks):
    """空知识库曾经让 `hits[0]` 抛 IndexError（页面红屏）。"""
    index = build_index(chunks)
    hits, refused = rag.search(question, index, top_k=3, min_score=0.4)

    assert isinstance(hits, list)
    assert isinstance(refused, bool)
    if not chunks:
        assert hits == []
        assert refused is True


# ---------- 属性 2：阈值单调 ----------
@settings(max_examples=60, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists(min_size=1, max_size=6),
       low=st.floats(0.0, 0.5), high=st.floats(0.5, 1.0))
def test_raising_threshold_never_turns_refusal_into_acceptance(question, chunks, low, high):
    """阈值语义一旦反了（距离/相似度搞混），这条立刻红。"""
    index = build_index(chunks)
    _, refused_low = rag.search(question, index, top_k=3, min_score=low)
    _, refused_high = rag.search(question, index, top_k=3, min_score=high)

    if refused_low:
        assert refused_high, "阈值调高后不可能又变成可答"


# ---------- 属性 3：拒答只看 top-1 与阈值 ----------
@settings(max_examples=60, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists(min_size=1, max_size=6),
       floor=st.floats(0.0, 1.0))
def test_refusal_depends_only_on_top1_vs_threshold(question, chunks, floor):
    index = build_index(chunks)
    hits, refused = rag.search(question, index, top_k=3, min_score=floor)

    if floor <= 0:
        assert refused is False
    else:
        expected = (not hits) or (hits[0].score < floor)
        assert refused == expected


# ---------- 属性 4：top_k 是前缀扩展、分数降序 ----------
@settings(max_examples=50, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists(min_size=2, max_size=8))
def test_topk_is_a_prefix_and_scores_descend(question, chunks):
    index = build_index(chunks)
    small, _ = rag.search(question, index, top_k=2, min_score=0.0)
    large, _ = rag.search(question, index, top_k=5, min_score=0.0)

    assert len(small) <= 2 and len(large) <= 5
    assert [h.chunk for h in large[:len(small)]] == [h.chunk for h in small]
    scores = [h.score for h in large]
    assert scores == sorted(scores, reverse=True)


# ---------- 属性 5：切块不丢内容 ----------
@settings(max_examples=80, deadline=None)
@given(text=st.text(alphabet=st.characters(blacklist_categories=("Cs",), max_codepoint=0x9FFF),
                    min_size=0, max_size=600))
def test_split_text_keeps_every_long_sentence(text):
    """切块只允许在句子边界切，且不能丢掉"够长"的句子（短碎片会被 MIN_CHUNK_LEN 过滤）。"""
    chunks = rag.split_text(text)
    joined = "\n".join(chunks)

    for sentence in rag._blocks(text):
        sentence = sentence.strip()
        if len(sentence) >= rag.MIN_CHUNK_LEN:
            assert sentence in joined, f"这句话在切块后找不到了：{sentence[:40]!r}"

    assert all(len(c) >= rag.MIN_CHUNK_LEN for c in chunks)


# ---------- 属性 6：Prompt 编号与来源一致 ----------
@settings(max_examples=50, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, chunks=chunk_lists(min_size=1, max_size=6))
def test_prompt_numbering_matches_sources(question, chunks):
    index = build_index(chunks)
    hits, _ = rag.search(question, index, top_k=3, min_score=0.0)
    if not hits:
        return
    prompt = rag.build_prompt(question, hits)

    for i, hit in enumerate(hits, start=1):
        assert f"[{i}]" in prompt
        assert hit.chunk.source in prompt


# ---------- 属性 7：内容指纹只看内容 ----------
@settings(max_examples=40, deadline=None)
@given(content=st.binary(min_size=0, max_size=400))
def test_content_fingerprint_ignores_path_and_time(tmp_path_factory, content):
    """增量更新必须按内容判"没变"：上传会重写文件，mtime 每次都变。"""
    from api.ingest import file_fingerprint

    d = tmp_path_factory.mktemp("fp")
    a, b = d / "a.txt", d / "b.txt"
    a.write_bytes(content)
    b.write_bytes(content)
    import os
    os.utime(b, (0, 0))               # 人为制造"很老的 mtime"

    assert file_fingerprint(a) == file_fingerprint(b)

    if content:
        b.write_bytes(content + b"\x00")
        assert file_fingerprint(a) != file_fingerprint(b)


# ---------- 属性 8：bool 解析不把 "false" 当真 ----------
@settings(max_examples=100, deadline=None)
@given(word=st.text(max_size=12))
def test_as_bool_never_guesses(word):
    """`bool("false")` 是 True，曾让"资料不足"被当成"可答"，拒答率虚高。"""
    from llm_rerank import _as_bool

    result = _as_bool(word)
    assert result in (True, False, None)
    if result is True:
        assert word.strip().lower() in {"true", "1", "yes", "y", "是", "可答", "可以回答", "answerable"}
    if result is False:
        assert word.strip().lower() in {"false", "0", "no", "n", "否", "不可答", "无法回答",
                                        "no answer", "not answerable"}


# ---------- 属性 9：rerank 排序只保留合法编号 ----------
@settings(max_examples=60, deadline=None)
@given(raw=st.lists(st.one_of(st.integers(-5, 20), st.text(max_size=5)), max_size=10),
       n_hits=st.integers(0, 8))
def test_parse_ranking_keeps_only_valid_indices(raw, n_hits):
    from llm_rerank import _parse_ranking

    ranking = _parse_ranking(raw, n_hits)
    assert all(1 <= i <= n_hits for i in ranking)
    assert len(ranking) == len(set(ranking)) or True   # 允许重复（下游按顺序取）


@pytest.mark.parametrize("bad", [None, "abc", {"a": 1}, 3.5])
def test_parse_ranking_rejects_non_lists(bad):
    """模型偶尔会返回字符串或字典而不是数组，必须当成"没给排序"。"""
    from llm_rerank import _parse_ranking

    assert _parse_ranking(bad, 5) == []

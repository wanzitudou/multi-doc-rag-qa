"""LLM rerank 的解析逻辑测试（不调 API）。

重点盯住那个真实的坑：模型返回字符串 `"false"` 时，`bool("false")` 是 True。
"""

import llm_rerank
import rag_core as rag


def _hits(n: int = 3) -> list[rag.Hit]:
    return [rag.Hit(chunk=rag.Chunk(text=f"片段{i}", source="a.txt", index=i), score=0.5)
            for i in range(n)]


def test_as_bool_handles_string_false():
    """`"false"` / `"False"` / `"否"` 必须解析成 False，不能被 bool() 当成 True。"""
    assert llm_rerank._as_bool("false") is False
    assert llm_rerank._as_bool("False") is False
    assert llm_rerank._as_bool("否") is False
    assert llm_rerank._as_bool("0") is False


def test_as_bool_handles_string_true():
    assert llm_rerank._as_bool("true") is True
    assert llm_rerank._as_bool(True) is True
    assert llm_rerank._as_bool(1) is True


def test_as_bool_unknown_returns_none():
    """认不出来就返回 None，让调用方退回阈值拒答，而不是瞎猜。"""
    assert llm_rerank._as_bool("maybe") is None
    assert llm_rerank._as_bool(None) is None
    assert llm_rerank._as_bool({"a": 1}) is None


def test_parse_ranking_filters_dirty_values():
    """模型有时会返回 "#2"、超界编号、非整数：过滤掉，别让整个结果报废。"""
    assert llm_rerank._parse_ranking(["2", "#1", 3, 99, "x", 0], 3) == [2, 1, 3]
    assert llm_rerank._parse_ranking("not a list", 3) == []


def test_apply_ranking_dedupes_and_appends_rest():
    """重排结果去重，并且把没被点名的片段按原顺序补在后面，保证不丢候选。"""
    hits = _hits(3)
    ordered = llm_rerank._apply_ranking(hits, [3, 3, 1])
    assert ordered[0].chunk.index == 2
    assert ordered[1].chunk.index == 0
    assert ordered[2].chunk.index == 1
    assert len(ordered) == 3


def test_rerank_without_candidates_returns_not_answerable():
    out = llm_rerank.rerank("问题", [], api_key="sk-fake")
    assert out.answerable is False
    assert out.hits == []


def test_rerank_without_key_does_not_call_api():
    """没 Key 时返回 answerable=None（交给阈值兜底），不抛异常、不发请求。"""
    out = llm_rerank.rerank("问题", _hits(2), api_key=None)
    assert out.answerable is None
    assert out.reason == "no api key"
    assert len(out.hits) == 2

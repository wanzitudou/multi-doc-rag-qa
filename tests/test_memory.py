"""多轮记忆的清洗规则（纯函数，不联网）。"""

from __future__ import annotations

from api.memory import _clean, _format_history


def test_clean_accepts_normal_rewrite():
    result = _clean("刷头多久换一次", "那它多久换一次")
    assert result.rewritten is True
    assert result.question == "刷头多久换一次"


def test_clean_strips_quotes_and_newlines():
    result = _clean('“刷头多久换一次”\n解释：补全了主语', "那它多久换一次")
    assert result.question == "刷头多久换一次"
    assert result.rewritten is True


def test_clean_rejects_explanatory_output():
    result = _clean("改写为：刷头多久换一次", "那它多久换一次")
    assert result.rewritten is False
    assert result.question == "那它多久换一次"


def test_clean_rejects_empty_and_too_long():
    assert _clean("", "原问题").question == "原问题"
    assert _clean("很长" * 60, "原问题").question == "原问题"


def test_clean_marks_unchanged_question():
    result = _clean("电池能用多久", "电池能用多久")
    assert result.rewritten is False


def test_format_history_keeps_recent_turns_in_order():
    history = [
        {"question": "第二问", "answer": "第二答"},
        {"question": "第一问", "answer": "第一答"},
    ]
    text = _format_history(history, turns=2)
    assert text.index("第一问") < text.index("第二问")   # 倒序取出后要翻正
    assert "Q: 第一问" in text and "A: 第一答" in text

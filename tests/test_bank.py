"""题库自洽性测试：标注本身错了，后面所有评测都是错的。

四条硬约束（任一不满足都会让评测结果不可信）：
1. 问题不重复（重复会让指标被放大）；
2. 每条可答题的 `facts` 正则，必须真的能在**标注的那份文档**里搜到；
   ——这条最关键：标签写错一个数字，检索评测就会把"错的命中"当成对的；
3. 拒答题不带 facts，可答题至少一个 fact；
4. `source` 必须是知识库里真实存在的文件（跨文档题写 `*`）。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import rag_core as rag
from eval_bank import (
    ANY,
    BANK,
    QTYPE_CONDITION,
    QTYPE_FACT,
    QTYPE_FAR_MISS,
    QTYPE_MULTI_HOP,
    QTYPE_NEAR_MISS,
    QTYPE_NEGATION,
    QTYPE_NUMERIC,
    QTYPE_PARAPHRASE,
    SOURCES,
)

KB = Path(rag.KNOWLEDGE_DIR)
ALLOWED_QTYPES = {
    QTYPE_NUMERIC, QTYPE_FACT, QTYPE_CONDITION, QTYPE_NEGATION,
    QTYPE_MULTI_HOP, QTYPE_PARAPHRASE, QTYPE_NEAR_MISS, QTYPE_FAR_MISS,
}
ALLOWED_LEVELS = {"easy", "medium", "hard"}


@pytest.fixture(scope="module")
def corpus() -> dict[str, str]:
    """每份文档的全文（拼接其片段即可，片段来自同一份原文）。"""
    chunks = rag.load_chunks()
    text: dict[str, str] = {}
    for chunk in chunks:
        text.setdefault(chunk.source, "")
        text[chunk.source] += chunk.text + "\n"
    return text


def test_questions_are_unique():
    seen = [i.question for i in BANK]
    assert len(seen) == len(set(seen)), "题库里有重复问题"


def test_every_source_exists(corpus):
    for item in BANK:
        assert item.source == ANY or item.source in SOURCES, item
    for source in SOURCES:
        assert source in corpus, f"知识库里没有 {source}"


def test_qtype_and_difficulty_are_valid():
    for item in BANK:
        assert item.qtype in ALLOWED_QTYPES, item
        assert item.difficulty in ALLOWED_LEVELS, item


def test_refusal_items_have_no_facts():
    for item in BANK:
        if item.should_refuse:
            assert item.facts == (), f"拒答题不该带 facts：{item.question}"
        else:
            assert item.facts, f"可答题必须有至少一个 fact：{item.question}"


def test_facts_are_findable_in_their_source(corpus):
    """标签必须能在标注文档里搜到——否则这条题会永远算"检索失败"。"""
    problems: list[str] = []
    for item in BANK:
        if item.should_refuse:
            continue
        haystacks = [corpus[s] for s in SOURCES] if item.source == ANY else [corpus[item.source]]
        for fact in item.facts:
            try:
                pattern = re.compile(fact)
            except re.error as exc:
                problems.append(f"{item.question}：正则非法 {fact!r}（{exc}）")
                continue
            if not any(pattern.search(text) for text in haystacks):
                problems.append(f"{item.question}：在 {item.source} 里找不到 {fact!r}")
    assert not problems, "标注与语料不一致：\n" + "\n".join(problems)


def test_bank_has_enough_coverage():
    """分层不是为了好看：类型与难度都要有足够样本，否则分层等于没分。"""
    from collections import Counter

    types = Counter(i.qtype for i in BANK)
    levels = Counter(i.difficulty for i in BANK)
    assert len(BANK) >= 120, f"题库太小（{len(BANK)}），指标分辨力不足"
    assert types[QTYPE_NEAR_MISS] >= 10, "近邻负样本太少，拒答边界测不出来"
    assert types[QTYPE_MULTI_HOP] >= 3
    assert levels["hard"] >= 10, "没有难题，区分不出方案差异"
    assert sum(1 for i in BANK if i.should_refuse) >= 20

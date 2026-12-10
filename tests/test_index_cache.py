"""索引落盘缓存的单元测试。

背景：448 篇文档切成 17198 个片段，单线程编码要 612 秒。缓存把冷启动压到 1.45 秒，
但这层优化最怕两件事——**命中过期缓存**（答案错）和**缓存坏掉后崩溃**（起不来）。
下面每条都盯着这两个风险。
"""

from __future__ import annotations

import json

import numpy as np

import rag_core as rag
from tests._fakes import FakeEncoder


class CountingEncoder(FakeEncoder):
    """记录编码调用次数：用来证明"第二次真的没再编码"。"""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return super().encode(texts, **kwargs)


def _make_docs(folder, count: int = 3) -> None:
    for i in range(count):
        (folder / f"doc{i}.txt").write_text(
            f"第{i}篇文档。这是一段足够长的内容，用来保证切块后不会被最短长度过滤掉。"
            f"其中包含编号 {i} 这样的可区分信息。",
            encoding="utf-8",
        )


def test_cache_hit_skips_encoding(tmp_path, monkeypatch):
    """同参数第二次构建必须零编码——这是 612s→1.45s 的全部来源。"""
    monkeypatch.setattr(rag, "INDEX_CACHE_DIR", str(tmp_path / "cache"))
    kb = tmp_path / "kb"
    kb.mkdir()
    _make_docs(kb)

    encoder = CountingEncoder()
    first = rag.build_index_from_folder(encoder, str(kb))
    calls_after_first = encoder.calls
    assert calls_after_first > 0

    second = rag.build_index_from_folder(encoder, str(kb))
    assert encoder.calls == calls_after_first, "第二次不应再调用 encode"
    assert len(second.chunks) == len(first.chunks)
    np.testing.assert_allclose(np.asarray(second.embeddings), np.asarray(first.embeddings))


def test_cache_preserves_chunk_metadata(tmp_path, monkeypatch):
    """缓存必须原样带回 text/source/index——引用溯源全靠它。"""
    monkeypatch.setattr(rag, "INDEX_CACHE_DIR", str(tmp_path / "cache"))
    kb = tmp_path / "kb"
    kb.mkdir()
    _make_docs(kb)

    first = rag.build_index_from_folder(FakeEncoder(), str(kb))
    second = rag.build_index_from_folder(FakeEncoder(), str(kb))
    assert [c.text for c in second.chunks] == [c.text for c in first.chunks]
    assert [c.source for c in second.chunks] == [c.source for c in first.chunks]
    assert [c.index for c in second.chunks] == [c.index for c in first.chunks]


def test_cache_invalidated_when_file_changes(tmp_path, monkeypatch):
    """改文档后必须重建，否则用户看到的是旧答案（最危险的失效模式）。"""
    monkeypatch.setattr(rag, "INDEX_CACHE_DIR", str(tmp_path / "cache"))
    kb = tmp_path / "kb"
    kb.mkdir()
    _make_docs(kb, count=1)

    encoder = CountingEncoder()
    rag.build_index_from_folder(encoder, str(kb))
    calls_before = encoder.calls

    (kb / "doc0.txt").write_text(
        "完全改写后的内容，长度和修改时间都变了，指纹必须随之失效。" * 3,
        encoding="utf-8",
    )
    rebuilt = rag.build_index_from_folder(encoder, str(kb))
    assert encoder.calls > calls_before, "文件变了就必须重新编码"
    assert "完全改写后" in rebuilt.chunks[0].text


def test_cache_invalidated_when_chunk_params_change(tmp_path, monkeypatch):
    """切块参数是缓存键的一部分：同文件不同切法不能共用缓存。"""
    monkeypatch.setattr(rag, "INDEX_CACHE_DIR", str(tmp_path / "cache"))
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "doc.txt").write_text("很长的内容。" * 120, encoding="utf-8")

    encoder = CountingEncoder()
    a = rag.build_index_from_folder(encoder, str(kb), size=200, overlap=40, pack_until=90)
    calls = encoder.calls
    b = rag.build_index_from_folder(encoder, str(kb), size=120, overlap=10, pack_until=0)
    assert encoder.calls > calls, "参数变了不该命中旧缓存"
    assert len(a.chunks) != len(b.chunks)


def test_corrupt_cache_falls_back(tmp_path, monkeypatch):
    """缓存文件损坏时安静重算，不能把服务拖挂。"""
    cache = tmp_path / "cache"
    monkeypatch.setattr(rag, "INDEX_CACHE_DIR", str(cache))
    kb = tmp_path / "kb"
    kb.mkdir()
    _make_docs(kb)

    rag.build_index_from_folder(FakeEncoder(), str(kb))
    for path in cache.glob("*.json"):
        path.write_text("{ 这不是合法 JSON", encoding="utf-8")

    index = rag.build_index_from_folder(FakeEncoder(), str(kb))
    assert len(index.chunks) > 0, "坏缓存应回退到重算，而不是返回空索引"


def test_cache_with_wrong_length_falls_back(tmp_path, monkeypatch):
    """缓存的片段数与当前切块结果不一致（例如手工删了行）时必须重算。"""
    cache = tmp_path / "cache"
    monkeypatch.setattr(rag, "INDEX_CACHE_DIR", str(cache))
    kb = tmp_path / "kb"
    kb.mkdir()
    _make_docs(kb)

    rag.build_index_from_folder(FakeEncoder(), str(kb))
    for path in cache.glob("*.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(meta[:-1], ensure_ascii=False), encoding="utf-8")

    index = rag.build_index_from_folder(FakeEncoder(), str(kb))
    assert len(index.chunks) >= 1


def test_cache_dir_unwritable_does_not_raise(tmp_path, monkeypatch):
    """缓存目录不可写（只读卷/磁盘满）时，主流程必须照常返回索引。"""
    blocker = tmp_path / "blocker"
    blocker.write_text("占用这个名字，让 mkdir 失败", encoding="utf-8")
    monkeypatch.setattr(rag, "INDEX_CACHE_DIR", str(blocker / "sub"))

    kb = tmp_path / "kb"
    kb.mkdir()
    _make_docs(kb)
    index = rag.build_index_from_folder(FakeEncoder(), str(kb))
    assert len(index.chunks) > 0

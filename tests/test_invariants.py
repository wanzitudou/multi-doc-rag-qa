"""不变量清单（docs/不变量清单-2026-12-10.md）里三个反例的回归测试。

每条都对应一次"系统曾经违反了自己的隐含假设"，删掉这些测试等于把反例放回去。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import rag_core as rag
from api.cache import AnswerCache
from api.ingest import ingest_file
from api.registry import Registry
from api.storage import VectorStore
from tests._fakes import FakeEncoder

DOC = (
    "第一节：电池标称续航 45 天，充满电约需 4.5 小时。\n\n"
    "第二节：IPX7 防水，可在一米深的水中浸泡三十秒。\n\n"
    "第三节：刷头建议每 3 个月更换一次，机身用黄灯提醒。\n\n"
    "第四节：保修期两年，报修走官网二维码或热线。\n"
)


@pytest.fixture()
def store(tmp_path: Path) -> VectorStore:
    return VectorStore(tmp_path / "chroma", collection="inv")


@pytest.fixture()
def registry(tmp_path: Path) -> Registry:
    return Registry(tmp_path / "app.db")


@pytest.fixture()
def doc(tmp_path: Path) -> Path:
    path = tmp_path / "doc.txt"
    path.write_text(DOC, encoding="utf-8")
    return path


def test_ingest_rolls_back_when_registry_fails(store, registry, doc, monkeypatch):
    """I4：登记表写失败时不允许留下孤儿片段（store 与登记表必须一致）。"""

    def boom(record):
        raise RuntimeError("模拟登记表写入失败")

    monkeypatch.setattr(registry, "save_document", boom)
    with pytest.raises(RuntimeError):
        ingest_file(doc, store, registry, FakeEncoder())

    assert store.count() == 0, "失败后向量库必须回滚干净"
    assert sum(d.chunks for d in registry.documents()) == 0


def test_registry_and_store_counts_agree_after_success(store, registry, doc):
    """I4 的正向：成功入库后两侧计数必须相等。"""
    result = ingest_file(doc, store, registry, FakeEncoder())
    assert result["action"] == "created"
    assert store.count() == result["chunks"]
    assert sum(d.chunks for d in registry.documents()) == store.count()


def test_chunk_params_change_triggers_reingest(store, registry, doc):
    """I6：切块参数变了必须重切，不能因为内容没变就跳过。"""
    first = ingest_file(doc, store, registry, FakeEncoder(), chunk_size=200, overlap=40, pack_until=90)
    assert first["action"] == "created"

    same = ingest_file(doc, store, registry, FakeEncoder(), chunk_size=200, overlap=40, pack_until=90)
    assert same["action"] == "unchanged", "参数与内容都没变，应当跳过"

    smaller = ingest_file(doc, store, registry, FakeEncoder(), chunk_size=40, overlap=10, pack_until=30)
    assert smaller["action"] == "updated", "切块参数变了必须重切"
    assert smaller["chunk_params"] == "40/10/30"
    # 片段变多说明真的重切了
    assert smaller["chunks"] > first["chunks"]


def test_answer_cache_key_covers_runtime_config():
    """I16：配置任一变化，缓存键必须变，否则旧配置的答案会被回放。"""
    base = ("问题", "vector", 5, 0.4, "78:2026-12-10T00:00:00")
    k = AnswerCache.make_key(*base, "m1|200/40/90|rerank=0:x|llm=a")
    assert k == AnswerCache.make_key(*base, "m1|200/40/90|rerank=0:x|llm=a")

    variants = [
        "m2|200/40/90|rerank=0:x|llm=a",        # 换向量模型
        "m1|100/20/50|rerank=0:x|llm=a",        # 换切块参数
        "m1|200/40/90|rerank=1:x|llm=a",        # 开 rerank
        "m1|200/40/90|rerank=0:x|llm=b",        # 换生成模型
    ]
    for config in variants:
        assert AnswerCache.make_key(*base, config) != k, f"配置变化未反映到键：{config}"


def test_upsert_rejects_length_mismatch(store):
    """I2：片段与向量数量不等时必须报错，而不是静默丢片段。"""
    chunks = [rag.Chunk(text=f"第{i}段内容够长一点用于测试", source="a.txt", index=i) for i in range(2)]
    with pytest.raises(Exception):
        store.upsert(chunks, np.zeros((3, 8), dtype=np.float32), fingerprint="f", doc_id="d")
    assert store.count() == 0

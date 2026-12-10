"""查询向量缓存：命中、透传、LRU 淘汰，三条都不能含糊。"""

from __future__ import annotations

import numpy as np

from api.cache import CachedEncoder


class CountingModel:
    """记录被调用次数的假模型。"""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls = 0
        self.batch_sizes: list[int] = []

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False, **kwargs):
        self.calls += 1
        self.batch_sizes.append(len(texts))
        return np.array([[float(len(t)), 1.0, 2.0, 3.0] for t in texts], dtype=np.float32)


def test_same_query_hits_cache():
    model = CountingModel()
    encoder = CachedEncoder(model, max_entries=8)

    first = encoder.encode(["电池能用多久"])
    second = encoder.encode(["电池能用多久"])

    assert model.calls == 1, "第二次应该命中缓存，不再调用模型"
    assert np.allclose(first, second)
    assert encoder.stats()["hits"] == 1
    assert encoder.stats()["hit_rate"] == 0.5


def test_batch_is_passed_through():
    """入库编码的是一批片段，不能进缓存（会白占内存且几乎不命中）。"""
    model = CountingModel()
    encoder = CachedEncoder(model, max_entries=8)
    encoder.encode(["a", "b", "c"])
    encoder.encode(["a", "b", "c"])

    assert model.calls == 2
    assert encoder.stats()["batch_passthrough"] == 2
    assert encoder.stats()["entries"] == 0


def test_lru_evicts_oldest():
    model = CountingModel()
    encoder = CachedEncoder(model, max_entries=2)
    for text in ("a1", "b2", "c3"):
        encoder.encode([text])

    stats = encoder.stats()
    assert stats["entries"] == 2
    # 最早的 a1 被淘汰：再问一次会重新编码
    before = model.calls
    encoder.encode(["a1"])
    assert model.calls == before + 1


def test_string_input_is_accepted():
    """rag_core 有时传 str，缓存层要能兼容，否则会静默绕过缓存。"""
    model = CountingModel()
    encoder = CachedEncoder(model)
    encoder.encode("电池能用多久")
    encoder.encode("电池能用多久")
    assert model.calls == 1


def test_attributes_are_proxied():
    class ModelWithAttr(CountingModel):
        max_seq_length = 512

    encoder = CachedEncoder(ModelWithAttr())
    assert encoder.max_seq_length == 512

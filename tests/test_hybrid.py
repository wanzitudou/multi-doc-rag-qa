"""混合检索（向量 + BM25 + RRF）的单元测试。

核心回归点：拒答必须看"向量路 top-1 的余弦分"，而不是融合后 top-k 里的最大余弦分。
否则 BM25 一旦把向量 top-1 挤出 top_k，就会把有答案的问题误判成"不可答"。
"""

import numpy as np

import hybrid_retrieval as hybrid
import rag_core as rag


class FakeModel:
    """按问题内容返回不同方向向量：带型号的问题偏"语义轴"，无关问题偏"噪声轴"。"""

    def encode(self, texts, normalize_embeddings=False, show_progress_bar=False, batch_size=32):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "天气" in text:
                vectors.append([0.0, 0.0, 1.0])
            else:
                vectors.append([1.0, 0.0, 0.0])
        return np.asarray(vectors, dtype=float)


CHUNKS = [
    rag.Chunk(text="标称续航 45 天，每天两次", source="a.txt", index=0),      # 向量最相关
    rag.Chunk(text="充电时间 4.5 小时", source="a.txt", index=1),
    rag.Chunk(text="公司的电机驱动算法叫 SmartPulse", source="b.txt", index=0),  # BM25 最相关
]


def make_index():
    # 三个片段都几乎落在同一方向（真实语料里片段向量本来就高度相似），
    # 只有第一维能和"天气"这类无关问题拉开差距。
    embeddings = np.array([
        [0.90, 0.4359, 0.00],
        [0.10, 0.9950, 0.00],
        [0.05, 0.9987, 0.00],
    ])
    return rag.Index(model=FakeModel(), chunks=list(CHUNKS), embeddings=embeddings)


def test_bm25_can_outrank_vector_top1():
    """构造一个"BM25 权重很大"的场景：融合后 top-1 不是向量 top-1，用来验证拒答逻辑。"""
    index = make_index()
    bm25 = hybrid.build_bm25(index.chunks)
    hits, _ = hybrid.search_hybrid(
        "smartpulse 是什么", index, bm25, top_k=1, rrf_k=60,
        min_score=0.0, vector_weight=1.0, bm25_weight=5.0,
    )
    assert hits[0].chunk.text.startswith("公司的电机驱动算法")   # BM25 把它顶到第一
    assert hits[0].cosine < 0.2                                  # 但它并不是向量 top-1


def test_refusal_uses_vector_top1_not_fused_max():
    """回归测试：向量 top-1 余弦 0.9 ≥ 阈值 0.8，就不该拒答，即使它被挤出 top-1。

    旧实现取融合后 top-k 的最大余弦（≈0.05），会把这道题误判成"资料里没有"。
    """
    index = make_index()
    bm25 = hybrid.build_bm25(index.chunks)
    hits, refused = hybrid.search_hybrid(
        "smartpulse 是什么", index, bm25, top_k=1,
        min_score=0.8, vector_weight=1.0, bm25_weight=5.0,
    )
    assert hits
    assert refused is False


def test_refusal_still_works_when_all_low():
    """向量整体都不相关时仍然要拒答，别修过头。"""
    index = make_index()
    bm25 = hybrid.build_bm25(index.chunks)
    _, refused = hybrid.search_hybrid(
        "今天天气怎么样", index, bm25, top_k=3,
        min_score=0.8, vector_weight=1.0, bm25_weight=0.3,
    )
    assert refused is True


def test_empty_index_returns_refusal():
    """空知识库：BM25Okapi 对空语料会除零，这里必须提前返回。"""
    index = rag.Index(model=FakeModel(), chunks=[], embeddings=np.zeros((0, 2)))
    bm25 = hybrid.build_bm25([])
    hits, refused = hybrid.search_hybrid("电池能用多久", index, bm25, top_k=5, min_score=0.4)
    assert hits == []
    assert refused is True


def test_tokenize_keeps_model_codes():
    """分词要把型号/英文保留下来，否则 BM25 对 IPX7 这类词毫无作用。"""
    tokens = hybrid.tokenize("IPX7 防水，SmartPulse 算法")
    assert "ipx7" in tokens
    assert "smartpulse" in tokens

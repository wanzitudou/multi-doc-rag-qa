"""检索 + 拒答 + Prompt 组装的单元测试。

用假模型替代 bge：`search` 只依赖 `model.encode` 和归一化后的向量矩阵，
所以给一个返回固定向量的替身就能精确控制"谁得分高"，不需要下载 95MB 权重。
"""

import numpy as np

import rag_core as rag


class FakeModel:
    """把文本映射成固定向量；记录是否被调用，方便断言"空索引没走模型"。"""

    def __init__(self, query_vector=None):
        self.query_vector = np.asarray(query_vector if query_vector is not None else [1.0, 0.0])
        self.calls = 0

    def encode(self, texts, normalize_embeddings=False, show_progress_bar=False, batch_size=32):
        self.calls += 1
        return np.stack([self.query_vector for _ in texts])


def make_index(chunks, embeddings):
    return rag.Index(model=FakeModel(), chunks=list(chunks), embeddings=np.asarray(embeddings))


def test_search_orders_by_cosine():
    """检索按余弦分降序，返回 top_k 个片段。"""
    chunks = [
        rag.Chunk(text="电池续航 45 天", source="a.txt", index=0),
        rag.Chunk(text="充电时间 4.5 小时", source="a.txt", index=1),
        rag.Chunk(text="防水等级 IPX7", source="b.txt", index=0),
    ]
    index = make_index(chunks, [[0.9, 0.1], [0.3, 0.9], [0.05, 0.99]])
    hits, refused = rag.search("电池", index, top_k=2, min_score=0.0)
    assert [h.chunk.text for h in hits] == ["电池续航 45 天", "充电时间 4.5 小时"]
    assert hits[0].score > hits[1].score
    assert refused is False


def test_refuse_when_below_threshold():
    """最高分低于阈值 → 拒答，调用方据此省掉一次 API 请求。"""
    chunks = [rag.Chunk(text="无关内容", source="a.txt", index=0)]
    index = make_index(chunks, [[0.2, 0.0]])
    hits, refused = rag.search("今天天气怎么样", index, top_k=3, min_score=0.4)
    assert hits and hits[0].score < 0.4
    assert refused is True


def test_no_refuse_when_threshold_disabled():
    """min_score=0 表示关闭阈值（评测时用），永远不拒答。"""
    chunks = [rag.Chunk(text="无关内容", source="a.txt", index=0)]
    index = make_index(chunks, [[0.05, 0.0]])
    _, refused = rag.search("随便问问", index, top_k=1, min_score=0.0)
    assert refused is False


def test_empty_index_does_not_crash():
    """空知识库：返回 ([], True)，不抛 IndexError/ZeroDivisionError，也不加载模型。"""
    index = make_index([], np.zeros((0, 2)))
    hits, refused = rag.search("电池能用多久", index, top_k=5, min_score=0.4)
    assert hits == []
    assert refused is True
    assert index.model.calls == 0


def test_generate_refuses_when_no_hits():
    """没有召回片段时直接返回兜底话术，不发请求（有 key 也不发）。"""
    assert rag.generate("电池能用多久", [], "sk-not-a-real-key") == rag.REFUSAL


def test_generate_without_key_reports_config_error():
    """没配 Key 时要给出可操作的提示，而不是抛异常。"""
    chunks = [rag.Chunk(text="电池续航 45 天", source="a.txt", index=0)]
    hits = [rag.Hit(chunk=chunks[0], score=0.9)]
    assert "DEEPSEEK_API_KEY" in rag.generate("电池能用多久", hits, None)


def test_build_prompt_numbers_sources_and_keeps_text():
    """Prompt 必须按 [1][2] 编号喂资料，并要求模型标注引用 —— 这是溯源能工作的前提。"""
    chunks = [
        rag.Chunk(text="标称续航 45 天。", source="产品手册.txt", index=0),
        rag.Chunk(text="实际约 4.5 小时充满。", source="常见问题.txt", index=2),
    ]
    hits = [rag.Hit(chunk=c, score=0.9) for c in chunks]
    prompt = rag.build_prompt("电池能用多久", hits)

    assert "[1] 来源：产品手册.txt" in prompt
    assert "[2] 来源：常见问题.txt" in prompt
    assert "标称续航 45 天。" in prompt
    assert "[1][2]" in prompt                     # 引用格式要求写在指令里
    assert "电池能用多久" in prompt
    assert prompt.rstrip().endswith("回答：") or "回答：" in prompt


def test_prompt_does_not_leak_outside_context():
    """参考资料之外的片段不能进 Prompt（防止串味）。"""
    hit = rag.Hit(chunk=rag.Chunk(text="只有这段是真的。", source="a.txt", index=0), score=0.5)
    prompt = rag.build_prompt("问题", [hit])
    assert "只有这段是真的。" in prompt
    assert prompt.count("来源：") == 1             # 只有一条资料，不该出现第二个编号

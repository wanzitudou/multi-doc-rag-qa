"""API 的端到端测试（TestClient + 真 Chroma + 假编码器/假 LLM）。

覆盖第二阶段验收标准里能自动化的部分：
- `/upload` 的三种 action（created / updated / unchanged）
- 增量更新后片段数不重复累加
- `/ask` 的 SSE 事件序列，以及"低分拒答时不调用大模型"
- `/history` 能查回上一轮问答
- 向量库重启不丢（换一个实例读同一个目录）
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import rag_core as rag
from api.ingest import ingest_file
from api.registry import Registry
from api.runtime import Runtime
from api.settings import Settings
from api.storage import VectorStore
from tests.api._helpers import TEST_DOC, FakeEncoder, FakeLLM, make_pdf


def upload(client: TestClient, path: Path, name: str | None = None, mime: str = "text/plain"):
    return client.post(
        "/upload",
        files={"file": (name or path.name, path.read_bytes(), mime)},
    )


def parse_sse(body: str) -> list[tuple[str, dict]]:
    """把 SSE 文本拆成 [(event, data), ...] —— 顺带验证帧格式确实是 event/data/空行。"""
    import json

    frames = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):]
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        assert event and data is not None, f"帧格式不对: {block!r}"
        frames.append((event, data))
    return frames


# ---------------- 健康检查 ----------------
def test_health_before_any_upload(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["chunks"] == 0
    assert body["collection"] == "kb_test"


# ---------------- 上传 / 增量 ----------------
def test_upload_creates_chunks(client: TestClient, doc_file: Path):
    resp = upload(client, doc_file)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["action"] == "created"
    assert body["chunks"] > 0
    assert body["source"] == "手册.txt"
    assert client.get("/health").json()["chunks"] == body["chunks"]


def test_second_upload_is_unchanged(client: TestClient, doc_file: Path):
    first = upload(client, doc_file).json()
    second = upload(client, doc_file).json()
    assert second["action"] == "unchanged"
    assert second["chunks"] == first["chunks"]
    assert second["doc_id"] == first["doc_id"]


def test_update_replaces_old_chunks(client: TestClient, doc_file: Path):
    """文件变短时，旧片段必须先删掉；否则片段数会只增不减，检索结果里会出现已删除的内容。"""
    first = upload(client, doc_file).json()
    doc_file.write_text("Q1：电池能用多久？\nA1：标称续航 45 天，按每天两次计算。"
                           "实测偏差不超过三天。", encoding="utf-8")
    second = upload(client, doc_file).json()

    assert second["action"] == "updated"
    assert second["doc_id"] == first["doc_id"]          # 同一份文档，id 不变
    assert second["chunks"] < first["chunks"]           # 片段变少了
    assert client.get("/health").json()["chunks"] == second["chunks"]


def test_upload_rejects_unsupported_type(client: TestClient, tmp_path: Path):
    bad = tmp_path / "坏文件.exe"
    bad.write_bytes(b"MZ fake")
    resp = upload(client, bad, mime="application/octet-stream")
    assert resp.status_code == 400
    assert "不支持的文件类型" in resp.json()["detail"]


def test_upload_rejects_empty_file(client: TestClient, tmp_path: Path):
    empty = tmp_path / "空.txt"
    empty.write_bytes(b"")
    assert upload(client, empty).status_code == 400


def test_upload_pdf(client: TestClient, tmp_path: Path):
    pdf = make_pdf(tmp_path / "说明书.pdf",
                   "battery lasts 45 days under normal use, two minutes per session")
    resp = upload(client, pdf, mime="application/pdf")
    assert resp.status_code == 200, resp.text
    assert resp.json()["action"] == "created"
    assert resp.json()["chunks"] >= 1


def test_upload_filename_is_sanitized(client: TestClient, doc_file: Path, runtime: Runtime):
    """带 ../ 的文件名不能被写到上传目录之外。"""
    resp = upload(client, doc_file, name="../../evil.txt")
    assert resp.status_code == 200
    saved = list(Path(runtime.settings.upload_dir).iterdir())
    assert [p.name for p in saved] == ["evil.txt"]
    assert all(p.parent == Path(runtime.settings.upload_dir) for p in saved)


def test_documents_list_and_delete(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    listing = client.get("/documents").json()
    assert [d["source"] for d in listing["documents"]] == ["手册.txt"]

    deleted = client.delete("/documents/手册.txt").json()
    assert deleted["deleted_chunks"] > 0
    assert client.get("/health").json()["chunks"] == 0
    assert client.get("/documents").json()["documents"] == []


# ---------------- 问答（SSE） ----------------
def test_ask_streams_hits_tokens_then_done(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    with client.stream("POST", "/ask", json={"question": "电池能用多久", "session_id": "s1",
                                             "top_k": 3}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())

    frames = parse_sse(body)
    events = [event for event, _ in frames]
    assert events[0] == "hits"          # 引用必须先到，前端才能先渲染来源
    assert events[-1] == "done"
    assert "token" in events

    sources = frames[0][1]["sources"]
    assert sources and sources[0]["source"] == "手册.txt"
    assert sources[0]["n"] == 1

    answer = "".join(data["text"] for event, data in frames if event == "token")
    assert "45 天" in answer
    assert frames[-1][1]["refused"] is False


def test_ask_refuses_and_does_not_call_llm(client: TestClient, doc_file: Path, runtime: Runtime):
    """相似度低于阈值时：返回拒答话术，且**不调用**大模型（这是省钱的关键）。"""
    upload(client, doc_file)
    runtime.settings = replace(runtime.settings, min_score=0.999)
    fake = runtime.llm_stream
    assert isinstance(fake, FakeLLM)

    resp = client.post("/ask", json={"question": "今天天气怎么样", "session_id": "s2"})
    frames = parse_sse(resp.text)

    assert frames[0][1]["refused"] is True
    assert frames[-1][1]["refused"] is True
    assert fake.calls == [], "拒答时不应调用大模型"


def test_history_records_qa(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    client.post("/ask", json={"question": "电池能用多久", "session_id": "s3"})

    history = client.get("/history", params={"session_id": "s3"}).json()
    assert history["session_id"] == "s3"
    assert len(history["items"]) == 1
    item = history["items"][0]
    assert item["question"] == "电池能用多久"
    assert "45 天" in item["answer"]
    assert item["sources"][0]["source"] == "手册.txt"
    assert item["elapsed_ms"] is not None


def test_history_is_isolated_by_session(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    client.post("/ask", json={"question": "电池能用多久", "session_id": "a"})
    assert client.get("/history", params={"session_id": "b"}).json()["items"] == []


# ---------------- 落盘 ----------------
def test_vectors_survive_new_process(tmp_path: Path):
    """换一个 VectorStore 实例读同一个目录 —— 模拟"重启容器后向量库还在"。"""
    settings = Settings(data_dir=tmp_path / "data", knowledge_dir=tmp_path / "kb")
    first = VectorStore(settings.chroma_dir, collection="kb_persist")
    Registry(settings.db_path)               # 建表

    doc = tmp_path / "资料.txt"
    doc.write_text(TEST_DOC, encoding="utf-8")
    registry = Registry(settings.db_path)
    ingest_file(doc, first, registry, FakeEncoder())
    assert first.count() > 0

    second = VectorStore(settings.chroma_dir, collection="kb_persist")
    assert second.count() == first.count()   # 重启后片段还在
    index = second.load_index(FakeEncoder())
    assert len(index.chunks) == second.count()
    assert {c.source for c in index.chunks} == {"资料.txt"}


def test_load_index_returns_similarity_scores(tmp_path: Path):
    """主链路是"读回向量 + numpy 余弦"，分数就是相似度（不是距离），所以 > 0.95 而不是 ≈ 0。"""
    settings = Settings(data_dir=tmp_path / "data2", knowledge_dir=tmp_path / "kb2")
    store = VectorStore(settings.chroma_dir, collection="kb_cos")
    encoder = FakeEncoder()

    chunks = [rag.Chunk(text=TEST_DOC, source="a.txt", index=0)]
    embeddings = encoder.encode([c.text for c in chunks], normalize_embeddings=True)
    store.upsert(chunks, embeddings, fingerprint="f", doc_id="d")

    index = store.load_index(encoder)
    hits, _ = rag.search(TEST_DOC, index, top_k=1, min_score=0.0)
    assert hits[0].score > 0.95


def test_chroma_query_converts_distance_to_similarity(tmp_path: Path):
    """走 Chroma 自己的 ANN 时，返回的 distance 必须换回相似度（1 − distance）。"""
    settings = Settings(data_dir=tmp_path / "data3", knowledge_dir=tmp_path / "kb3")
    store = VectorStore(settings.chroma_dir, collection="kb_ann")
    encoder = FakeEncoder()

    chunks = [rag.Chunk(text=TEST_DOC, source="a.txt", index=0),
              rag.Chunk(text="今天天气不错，适合出门散步。", source="a.txt", index=1)]
    embeddings = encoder.encode([c.text for c in chunks], normalize_embeddings=True)
    store.upsert(chunks, embeddings, fingerprint="f", doc_id="d")

    query_vector = encoder.encode([TEST_DOC], normalize_embeddings=True)[0]
    nearest = store.query(query_vector, top_k=2)[0]

    assert nearest["source"] == "a.txt" and nearest["index"] == 0
    assert nearest["score"] > 0.95          # 同一段文本：相似度接近 1（距离接近 0）
    # 若忘了换算，Chroma 会给出 0.0 左右的"距离"，这里会立刻失败


def test_ann_query_agrees_with_numpy_ranking(tmp_path: Path):
    """ANN（Chroma）与暴力检索（numpy）的 top-1 必须一致，否则"换存储"会悄悄改变结果。"""
    settings = Settings(data_dir=tmp_path / "data4", knowledge_dir=tmp_path / "kb4")
    store = VectorStore(settings.chroma_dir, collection="kb_agree")
    encoder = FakeEncoder()

    texts = [TEST_DOC, "今天天气不错，适合出门散步。", "电池标称续航 45 天，充满约 4.5 小时。"]
    chunks = [rag.Chunk(text=t, source="a.txt", index=i) for i, t in enumerate(texts)]
    embeddings = encoder.encode(texts, normalize_embeddings=True)
    store.upsert(chunks, embeddings, fingerprint="f", doc_id="d")

    question = "电池能用多久"
    query_vector = encoder.encode([question], normalize_embeddings=True)[0]

    ann_top = store.query(query_vector, top_k=1)[0]
    hits, _ = rag.search(question, store.load_index(encoder), top_k=1, min_score=0.0)

    assert (ann_top["source"], ann_top["index"]) == (hits[0].chunk.source, hits[0].chunk.index)
    assert abs(ann_top["score"] - hits[0].score) < 1e-4


# ---------------- 检索策略（第三阶段） ----------------
def test_ask_accepts_hybrid_strategy(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    resp = client.post("/ask", json={"question": "电池能用多久", "session_id": "s5",
                                     "strategy": "hybrid"})
    frames = parse_sse(resp.text)
    assert frames[0][0] == "hits"
    assert frames[0][1]["strategy"] == "hybrid"
    assert frames[-1][1]["refused"] is False


def test_ask_rejects_unknown_strategy(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    resp = client.post("/ask", json={"question": "电池能用多久", "strategy": "magic"})
    assert resp.status_code == 422      # pydantic 的 Literal 直接拦下来，不进入检索


# ---------------- 检索策略（第三阶段） ----------------
def test_ask_accepts_hybrid_strategy(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    resp = client.post("/ask", json={"question": "电池能用多久", "session_id": "s5",
                                     "strategy": "hybrid"})
    frames = parse_sse(resp.text)
    assert frames[0][0] == "hits"
    assert frames[0][1]["strategy"] == "hybrid"
    assert frames[-1][1]["refused"] is False


def test_ask_rejects_unknown_strategy(client: TestClient, doc_file: Path):
    upload(client, doc_file)
    resp = client.post("/ask", json={"question": "电池能用多久", "strategy": "magic"})
    assert resp.status_code == 422      # pydantic 的 Literal 直接拦下来，不进入检索

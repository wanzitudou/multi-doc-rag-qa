"""接口层的属性测试：每个属性对应一个修过的 bug。

| 属性 | 对应的 bug |
|---|---|
| SSE 帧顺序恒为 hits → token* → done | 事件顺序/重复 done |
| 拒答时绝不调用大模型 | 拒答路径仍然打了 API（花钱 + 幻觉） |
| 历史按会话隔离 | 会话串号，看到别人的问题 |
| 同内容重复上传判 `unchanged` | 用 mtime 做指纹 → 永远"已变化" |
| 空/纯空白文件被拒 | 空文档静默入库，检索结果为空 |
| 文件名清洗后不含路径分隔符 | 路径穿越 / 中文名被系统拒绝 |
| 配了 Key 就必须带对 Key | `/ask` 是个开放钱包 |
| 限流预算不超发 | 令牌桶算错，超发配额 |
| 没有 `/ask` 时 p95 必须是 0 | 指标口径被 `/health` 稀释 |
| 上传后答案缓存必失效 | 知识库变了还回放旧答案 |

每个 example 都重建一个应用（避免状态跨 example 泄漏），所以 max_examples 取得小。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from fastapi.testclient import TestClient

from api.cache import AnswerCache, CachedEncoder
from api.main import create_app
from api.registry import Registry
from api.runtime import Runtime, empty_index
from api.settings import Settings
from api.storage import VectorStore
from retrieval import Retriever
from tests._fakes import FakeEncoder
from tests.api._helpers import FakeLLM

NO_FIXTURE = [HealthCheck.function_scoped_fixture]
question_st = st.text(min_size=1, max_size=30).filter(lambda s: s.strip() != "")
doc_st = st.text(alphabet=st.characters(blacklist_categories=("Cs",), max_codepoint=0x9FFF),
                 min_size=80, max_size=300).filter(lambda s: s.strip() != "")


def make_client(tmp_path: Path, **overrides) -> tuple[TestClient, Runtime, FakeLLM]:
    base = dict(
        data_dir=tmp_path / "data",
        knowledge_dir=tmp_path / "kb",
        collection="prop",
        top_k=5,
        min_score=0.0,
        api_key_env="TEST_NO_SUCH_KEY",
    )
    base.update(overrides)          # 允许调用方覆盖 min_score / api_keys 等
    settings = Settings(**base)
    encoder = CachedEncoder(FakeEncoder(), max_entries=64)
    llm = FakeLLM()
    runtime = Runtime(
        settings=settings,
        encoder=encoder,
        store=VectorStore(settings.chroma_dir, collection=settings.collection),
        registry=Registry(settings.db_path),
        retriever=Retriever(empty_index(encoder), strategy="vector"),
        answer_cache=AnswerCache(64),
        llm_stream=llm,
    )
    app = create_app(runtime_factory=lambda: runtime, settings=settings)
    return TestClient(app), runtime, llm


def upload(client: TestClient, name: str, text: str):
    return client.post("/upload", files={"file": (name, text.encode("utf-8"), "text/plain")})


def parse_frames(body: str) -> list[tuple[str, dict]]:
    import json

    frames = []
    for block in body.split("\n\n"):
        if not block.strip():
            continue
        event = block.split("\n", 1)[0].replace("event: ", "").strip()
        data = json.loads(block.split("data: ", 1)[1])
        frames.append((event, data))
    return frames


# ---------- 属性 1：SSE 帧顺序 ----------
@settings(max_examples=12, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, doc=doc_st)
def test_sse_frames_are_ordered_and_complete(tmp_path_factory, question, doc):
    client, _, _ = make_client(tmp_path_factory.mktemp("sse"))
    with client:
        upload(client, "a.txt", doc)
        resp = client.post("/ask", json={"question": question, "session_id": "s"})
        frames = parse_frames(resp.text)

    events = [e for e, _ in frames]
    assert events[0] == "hits"
    assert events[-1] == "done"
    assert events.count("done") == 1
    assert all(e in ("hits", "token", "done") for e in events)
    hits_data, done_data = frames[0][1], frames[-1][1]
    assert hits_data["refused"] == done_data["refused"]
    assert hits_data["request_id"] == done_data["request_id"]


# ---------- 属性 2：拒答不调用大模型 ----------
@settings(max_examples=10, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, doc=doc_st)
def test_refusal_never_calls_llm(tmp_path_factory, question, doc):
    client, _, llm = make_client(tmp_path_factory.mktemp("refuse"), min_score=0.99)
    with client:
        upload(client, "a.txt", doc)
        frames = parse_frames(client.post("/ask", json={"question": question}).text)

    assert frames[0][1]["refused"] is True
    assert llm.calls == [], "拒答时不应调用大模型"


# ---------- 属性 3：历史按会话隔离 ----------
@settings(max_examples=10, deadline=None, suppress_health_check=NO_FIXTURE)
@given(qa=question_st, qb=question_st, doc=doc_st)
def test_history_is_isolated_per_session(tmp_path_factory, qa, qb, doc):
    client, _, _ = make_client(tmp_path_factory.mktemp("hist"))
    with client:
        upload(client, "a.txt", doc)
        client.post("/ask", json={"question": qa, "session_id": "A"})
        client.post("/ask", json={"question": qb, "session_id": "B"})

        a_items = client.get("/history", params={"session_id": "A"}).json()["items"]
        b_items = client.get("/history", params={"session_id": "B"}).json()["items"]

    assert [i["question"] for i in a_items] == [qa]
    assert [i["question"] for i in b_items] == [qb]


# ---------- 属性 4：同内容重复上传 ----------
@settings(max_examples=10, deadline=None, suppress_health_check=NO_FIXTURE)
@given(doc=doc_st, other=doc_st)
def test_same_content_uploads_are_unchanged(tmp_path_factory, doc, other):
    client, _, _ = make_client(tmp_path_factory.mktemp("fp"))
    with client:
        first = upload(client, "a.txt", doc).json()
        second = upload(client, "a.txt", doc).json()
        assert first["action"] == "created"
        assert second["action"] == "unchanged", "内容没变就必须判 unchanged"

        if other != doc:
            third = upload(client, "a.txt", other).json()
            assert third["action"] == "updated", "内容变了必须重算"


# ---------- 属性 5：空白文件被拒 ----------
@settings(max_examples=10, deadline=None, suppress_health_check=NO_FIXTURE)
@given(blob=st.text(alphabet=" \t\n\r　", max_size=40))
def test_blank_file_is_rejected(tmp_path_factory, blob):
    client, _, _ = make_client(tmp_path_factory.mktemp("blank"))
    with client:
        resp = upload(client, "blank.txt", blob)
        docs = client.get("/documents").json()["documents"]
    assert resp.status_code in (400, 422), f"空白文档不能静默入库：{resp.status_code}"
    assert docs == [], "被拒绝的文档不应该出现在登记表里"


# ---------- 属性 6：文件名清洗 ----------
@settings(max_examples=15, deadline=None, suppress_health_check=NO_FIXTURE)
@given(name=st.text(min_size=1, max_size=30), doc=doc_st)
def test_uploaded_filename_is_sanitized(tmp_path_factory, name, doc):
    client, runtime, _ = make_client(tmp_path_factory.mktemp("name"))
    with client:
        resp = upload(client, name.replace("/", "_"), doc)
    if resp.status_code != 200:
        return
    source = resp.json()["source"]
    assert "/" not in source and "\\" not in source
    assert ".." not in source
    assert all(c not in source for c in ':*?"<>|')


# ---------- 属性 7：鉴权 ----------
@settings(max_examples=8, deadline=None, suppress_health_check=NO_FIXTURE)
@given(wrong=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=20),
       doc=doc_st)
def test_api_key_is_required_when_configured(tmp_path_factory, wrong, doc):
    client, _, _ = make_client(tmp_path_factory.mktemp("auth"), api_keys=("right-key",))
    with client:
        upload(client, "a.txt", doc)          # 没带 Key
        assert client.post("/ask", json={"question": "x"}).status_code == 401
        bad = client.post("/ask", json={"question": "x"}, headers={"X-API-Key": wrong})
        assert bad.status_code == 401
        ok = client.post("/ask", json={"question": "x"}, headers={"X-API-Key": "right-key"})
        assert ok.status_code == 200
        assert client.get("/health").status_code == 200, "探针不能被鉴权拦住"


# ---------- 属性 8：限流预算 ----------
@settings(max_examples=6, deadline=None, suppress_health_check=NO_FIXTURE)
@given(burst=st.integers(1, 4))
def test_rate_limit_never_exceeds_burst(tmp_path_factory, burst):
    client, _, _ = make_client(
        tmp_path_factory.mktemp("rate"),
        api_keys=("k",), rate_limit_burst=burst, rate_limit_rps=0.0001,
    )
    with client:
        codes = [
            client.post("/ask", json={"question": "x"}, headers={"X-API-Key": "k"}).status_code
            for _ in range(burst + 2)
        ]

    allowed = sum(1 for c in codes if c == 200)
    assert allowed <= burst, f"放行数 {allowed} 超过 burst {burst}：{codes}"
    assert codes[-1] == 429


# ---------- 属性 9：指标口径 ----------
@settings(max_examples=6, deadline=None, suppress_health_check=NO_FIXTURE)
@given(health_calls=st.integers(1, 6))
def test_latency_scope_excludes_health(tmp_path_factory, health_calls):
    """只调 /health 时，/ask 的 p95 必须是 0 —— 否则口径被探针稀释。"""
    client, _, _ = make_client(tmp_path_factory.mktemp("metrics"))
    with client:
        for _ in range(health_calls):
            client.get("/health")
        snap = client.get("/metrics").json()

    assert snap["latency_scope"] == "/ask"
    assert snap["latency_ms"]["p95"] == 0.0
    assert snap["by_path"]["/health"]["count"] == health_calls


# ---------- 属性 10：上传后答案缓存必失效 ----------
@settings(max_examples=8, deadline=None, suppress_health_check=NO_FIXTURE)
@given(question=question_st, doc=doc_st, extra=doc_st)
def test_answer_cache_never_survives_an_upload(tmp_path_factory, question, doc, extra):
    client, _, _ = make_client(tmp_path_factory.mktemp("cache"))
    with client:
        upload(client, "a.txt", doc)
        first = parse_frames(client.post("/ask", json={"question": question}).text)
        second = parse_frames(client.post("/ask", json={"question": question}).text)
        assert first[0][1]["cached"] is False
        assert second[0][1]["cached"] is True, "同问题同版本应命中缓存"

        upload(client, "b.txt", extra)
        third = parse_frames(client.post("/ask", json={"question": question}).text)
        assert third[0][1]["cached"] is False, "知识库变了，旧答案必须失效"


# ---------- 属性 11：向量缓存的确定性 ----------
@settings(max_examples=20, deadline=None, suppress_health_check=NO_FIXTURE)
@given(text=st.text(min_size=2, max_size=40))
def test_embedding_cache_is_deterministic(tmp_path_factory, text):
    model = FakeEncoder()
    encoder = CachedEncoder(model, max_entries=8)
    first = encoder.encode([text])
    second = encoder.encode([text])

    assert (first == second).all(), "同文本两次编码必须完全一致"
    stats = encoder.stats()
    assert stats["hits"] == 1 and stats["misses"] == 1
    encoder.encode([text, text])               # 批量调用不进缓存
    assert encoder.stats()["batch_passthrough"] == 1

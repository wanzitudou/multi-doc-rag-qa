"""整段回答缓存的三条不变量：命中不调模型、知识库变了要失效、参数不同不共用。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.runtime import Runtime
from tests.api._helpers import FakeLLM
from tests.api.test_api import parse_sse, upload


def ask(client: TestClient, question: str, **extra) -> tuple[dict, str]:
    resp = client.post("/ask", json={"question": question, "session_id": "c1", **extra})
    frames = parse_sse(resp.text)
    answer = "".join(d["text"] for e, d in frames if e == "token")
    return frames[0][1], answer


def test_second_identical_question_is_served_from_cache(client: TestClient,
                                                        runtime: Runtime,
                                                        doc_file: Path):
    upload(client, doc_file)
    fake = runtime.llm_stream
    assert isinstance(fake, FakeLLM)

    first_hits, first_answer = ask(client, "电池能用多久")
    assert first_hits["cached"] is False
    assert len(fake.calls) == 1

    second_hits, second_answer = ask(client, "电池能用多久")
    assert second_hits["cached"] is True
    assert len(fake.calls) == 1, "缓存命中后不应再调用大模型"
    assert second_answer == first_answer
    assert second_hits["sources"] == first_hits["sources"]


def test_upload_invalidates_cache(client: TestClient, runtime: Runtime, tmp_path: Path,
                                  doc_file: Path):
    upload(client, doc_file)
    ask(client, "电池能用多久")

    extra = tmp_path / "新增.txt"
    extra.write_text(
        "刷头保养说明：建议每三个月更换一次刷头，机身会用黄色指示灯提醒。\n"
        "长时间不更换会导致刷毛变形、清洁效率下降，还可能滋生细菌。",
        encoding="utf-8",
    )
    assert upload(client, extra).status_code == 200, "新增文档必须真的入库，否则这个用例没意义"

    hits, _ = ask(client, "电池能用多久")
    assert hits["cached"] is False, "知识库变了，旧答案必须失效"


def test_different_params_do_not_share_cache(client: TestClient, runtime: Runtime,
                                            doc_file: Path):
    upload(client, doc_file)
    fake = runtime.llm_stream

    ask(client, "电池能用多久", top_k=3)
    hits, _ = ask(client, "电池能用多久", top_k=5)

    assert hits["cached"] is False
    assert len(fake.calls) == 2


def test_strategy_is_part_of_cache_key(client: TestClient, runtime: Runtime, doc_file: Path):
    upload(client, doc_file)
    ask(client, "电池能用多久", strategy="vector")
    hits, _ = ask(client, "电池能用多久", strategy="hybrid")
    assert hits["cached"] is False


def test_cache_hit_is_counted_in_metrics(client: TestClient, runtime: Runtime, doc_file: Path):
    upload(client, doc_file)
    ask(client, "电池能用多久")
    ask(client, "电池能用多久")

    snap = client.get("/metrics").json()
    assert snap["ask"]["total"] == 2
    assert snap["ask"]["served_from_cache"] == 1
    # 第一次问答会编码一次 query（miss 并写入缓存）；第二次走答案缓存，不经过编码
    assert snap["embed_cache"]["entries"] >= 1
    assert snap["embed_cache"]["capacity"] == 64

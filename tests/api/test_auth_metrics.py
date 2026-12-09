"""第四阶段：鉴权、限流、指标、结构化日志。

四条边界都要有测试，否则"加了鉴权"只是口头承诺：
1. 配了 Key 之后，不带 Key / 带错 Key → 401；
2. 正确 Key → 正常问答；`/health`、`/metrics` 不受影响（探针不能被拦）；
3. 令牌桶耗尽 → 429 且带 `Retry-After`；
4. `/metrics` 的计数与 `/ask` 的真实行为一致，日志里有可串联的 request_id。
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.runtime import Runtime
from tests.api.test_api import parse_sse, upload

KEY = "test-key-123"


@pytest.fixture()
def auth_client(runtime: Runtime) -> TestClient:
    runtime.settings = replace(runtime.settings, api_keys=(KEY,),
                               rate_limit_rps=100.0, rate_limit_burst=100)
    app = create_app(runtime_factory=lambda: runtime, settings=runtime.settings)
    with TestClient(app) as client:
        yield client


def test_missing_key_is_rejected(auth_client: TestClient):
    resp = auth_client.post("/ask", json={"question": "电池能用多久"})
    assert resp.status_code == 401
    assert "X-API-Key" in resp.json()["detail"]


def test_wrong_key_is_rejected(auth_client: TestClient):
    resp = auth_client.post("/ask", json={"question": "电池能用多久"},
                            headers={"X-API-Key": "nope"})
    assert resp.status_code == 401


def test_valid_key_passes(auth_client: TestClient, doc_file: Path):
    upload_resp = auth_client.post(
        "/upload",
        files={"file": (doc_file.name, doc_file.read_bytes(), "text/plain")},
        headers={"X-API-Key": KEY},
    )
    assert upload_resp.status_code == 200

    resp = auth_client.post("/ask", json={"question": "电池能用多久"},
                            headers={"X-API-Key": KEY})
    assert resp.status_code == 200
    assert parse_sse(resp.text)[-1][1]["refused"] is False


def test_health_and_metrics_stay_open(auth_client: TestClient):
    assert auth_client.get("/health").status_code == 200
    assert auth_client.get("/metrics").status_code == 200


def test_rate_limit_returns_429_with_retry_after(runtime: Runtime, doc_file: Path):
    runtime.settings = replace(runtime.settings, api_keys=(KEY,),
                               rate_limit_rps=0.01, rate_limit_burst=1)
    app = create_app(runtime_factory=lambda: runtime, settings=runtime.settings)
    with TestClient(app) as client:
        headers = {"X-API-Key": KEY}
        first = client.post("/ask", json={"question": "今天天气怎么样"}, headers=headers)
        assert first.status_code == 200

        second = client.post("/ask", json={"question": "今天天气怎么样"}, headers=headers)
        assert second.status_code == 429
        assert float(second.headers["Retry-After"]) > 0


def test_metrics_counts_asks_and_refusals(runtime: Runtime, doc_file: Path):
    # 把阈值拉到 0.99：假编码器下任何问题都会低于它，于是两问都被拒答。
    # 这里验的是"指标跟着真实行为走"，不是相似度算法本身。
    runtime.settings = replace(runtime.settings, api_keys=(KEY,), min_score=0.99)
    app = create_app(runtime_factory=lambda: runtime, settings=runtime.settings)
    with TestClient(app) as client:
        headers = {"X-API-Key": KEY}
        client.post("/upload",
                    files={"file": (doc_file.name, doc_file.read_bytes(), "text/plain")},
                    headers=headers)
        client.post("/ask", json={"question": "电池能用多久"}, headers=headers)
        client.post("/ask", json={"question": "今天天气怎么样"}, headers=headers)

        snap = client.get("/metrics").json()
    assert snap["ask"]["total"] == 2
    assert snap["ask"]["refused"] == 2
    assert snap["ask"]["refusal_rate"] == 1.0
    assert snap["ask"]["by_strategy"].get("vector") == 2
    assert snap["by_path"]["/ask"]["count"] == 2
    assert snap["latency_ms"]["p95"] >= 0


def test_metrics_prometheus_format(auth_client: TestClient):
    text = auth_client.get("/metrics", params={"format": "prometheus"}).text
    assert "rag_ask_total" in text
    assert 'rag_ask_refusal_rate' in text
    assert text.endswith("\n")


def test_structured_log_contains_request_id(auth_client: TestClient, doc_file: Path,
                                           caplog):
    headers = {"X-API-Key": KEY}
    auth_client.post("/upload",
                     files={"file": (doc_file.name, doc_file.read_bytes(), "text/plain")},
                     headers=headers)

    caplog.set_level(logging.INFO, logger="rag.ask")
    resp = auth_client.post("/ask", json={"question": "电池能用多久"}, headers=headers)
    request_id = dict(parse_sse(resp.text)[0][1])["request_id"]

    lines = [json.loads(r.getMessage()) for r in caplog.records
             if r.name == "rag.ask" and r.getMessage().startswith("{")]
    assert lines, "没有结构化日志"
    entry = lines[-1]
    assert entry["request_id"] == request_id
    assert entry["strategy"] == "vector"
    assert entry["refused"] is False
    assert entry["hits"] >= 1

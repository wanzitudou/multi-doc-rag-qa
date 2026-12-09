"""多轮记忆在接口层的三条行为：改写生效、无历史不调用、关掉开关不调用。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from api.memory import RewriteResult
from api.runtime import Runtime
from tests.api.test_api import parse_sse, upload


class RecordingRewriter:
    """假改写器：记录调用，并给出一句固定的"补全后问题"。"""

    def __init__(self, rewritten: str = "刷头多久换一次") -> None:
        self.rewritten = rewritten
        self.calls: list[tuple[str, int]] = []

    async def __call__(self, question, history, api_key, model, base_url, turns):
        self.calls.append((question, len(history)))
        if not history:
            return RewriteResult(question, False, "无历史")
        return RewriteResult(self.rewritten, True)


def ask(client: TestClient, question: str, session_id: str) -> dict:
    resp = client.post("/ask", json={"question": question, "session_id": session_id})
    return dict(parse_sse(resp.text)[0][1])


def test_followup_question_is_rewritten(client: TestClient, runtime: Runtime, doc_file: Path):
    upload(client, doc_file)
    fake = RecordingRewriter()
    runtime.rewriter = fake

    first = ask(client, "电池能用多久", "mem1")
    assert first["rewritten"] is False
    assert fake.calls == []              # 第一轮没有历史，连改写函数都不进

    second = ask(client, "那它多久换一次", "mem1")
    assert second["rewritten"] is True
    assert second["search_question"] == "刷头多久换一次"
    assert second["question"] == "那它多久换一次"     # 原话保留在事件里
    assert len(fake.calls) == 1 and fake.calls[0][1] >= 1   # 第二轮拿到了历史


def test_no_history_means_no_llm_call(client: TestClient, runtime: Runtime, doc_file: Path):
    upload(client, doc_file)
    fake = RecordingRewriter()
    runtime.rewriter = fake

    ask(client, "电池能用多久", "fresh-session")
    assert fake.calls == []          # 没有历史时连模型都不该碰


def test_memory_can_be_disabled(client: TestClient, runtime: Runtime, doc_file: Path):
    from dataclasses import replace

    upload(client, doc_file)
    fake = RecordingRewriter()
    runtime.rewriter = fake
    ask(client, "电池能用多久", "mem3")

    runtime.settings = replace(runtime.settings, memory_enabled=False)
    payload = ask(client, "那它多久换一次", "mem3")
    assert payload["rewritten"] is False
    assert len(fake.calls) == 0


def test_rewrite_failure_falls_back(client: TestClient, runtime: Runtime, doc_file: Path):
    upload(client, doc_file)
    ask(client, "电池能用多久", "mem4")

    async def boom(*args, **kwargs):
        raise RuntimeError("模拟改写失败")

    runtime.rewriter = boom
    payload = ask(client, "那它多久换一次", "mem4")
    assert payload["rewritten"] is False
    assert payload["search_question"] == "那它多久换一次"

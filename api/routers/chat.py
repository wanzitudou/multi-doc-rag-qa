"""问答路由：`POST /ask`（SSE 流式）+ `GET /history`（会话历史）。

SSE 的四个事件，顺序固定：
1. `hits`    —— 引用来源（在第一个 token 之前发出，前端可以先渲染"出处"），
                同时回报本次用的 `strategy` 与是否 `reranked`
2. `token`   —— 一个或多个增量文本（参考 0~N 次）
3. `done`    —— 结束，带 `refused` 与 `elapsed_ms`
异常情况不会中断流，而是把错误文本作为 token 发出去，客户端总能收到 `done`。
**客户端中途断开时不写历史**：宁可没有记录，也不让半截答案进历史（`/history` 里只应有完整回答）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import AsyncIterator

import rag_core as rag
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ..auth import require_api_key

from ..schemas import AskRequest, HistoryResponse
from ._common import runtime_of, sse_frame

router = APIRouter(dependencies=[Depends(require_api_key)])
log = logging.getLogger("rag.ask")


@router.post("/ask")
async def ask(payload: AskRequest, request: Request) -> StreamingResponse:
    rt = runtime_of(request)
    started = time.perf_counter()
    session_id = payload.session_id or "default"
    request_id = uuid.uuid4().hex[:8]
    metrics = request.app.state.metrics

    # 多轮记忆：把"那它呢"改写成独立问题再检索（无历史/关开关/失败都原样返回）。
    # 改写只影响检索用的 query，历史里仍记录用户原话。
    rewrite = await rt.rewrite(session_id, payload.question)
    search_question = rewrite.question

    # 检索是 CPU 密集的（句向量编码 + 余弦），必须在**线程池**里跑。
    # 直接在 async 函数里调用会堵住事件循环：实测 4 并发检索时 /health 的 p95
    # 从 4.5ms 涨到 155.8ms（34 倍），也就是"一个用户提问，其他人全在等"。
    result = await asyncio.to_thread(
        rt.search, search_question, payload.top_k, payload.strategy
    )
    hits, refused = result.hits, result.refused
    sources = rt.sources(hits)

    async def event_stream() -> AsyncIterator[str]:
        yield sse_frame("hits", {
            "request_id": request_id,
            "question": payload.question,
            "search_question": search_question,
            "rewritten": rewrite.rewritten,
            "refused": refused,
            "strategy": result.strategy,
            "reranked": result.reranked,
            "sources": sources,
        })

        if refused:
            # 拒答时**不调用**大模型：这是省钱与压幻觉的关键一步
            text = rag.REFUSAL
            yield sse_frame("token", {"text": text})
            elapsed = int((time.perf_counter() - started) * 1000)
            await asyncio.to_thread(
                rt.registry.add_history, session_id, payload.question, text, sources, elapsed
            )
            metrics.record_ask(result.strategy, True, rewrite.rewritten)
            log.info(json.dumps({
                "event": "ask", "request_id": request_id, "session": session_id,
                "strategy": result.strategy, "rewritten": rewrite.rewritten,
                "refused": True, "hits": len(hits), "elapsed_ms": elapsed,
                "question": payload.question[:60],
            }, ensure_ascii=False))
            yield sse_frame("done", {"request_id": request_id, "refused": True,
                                     "elapsed_ms": elapsed})
            return

        pieces: list[str] = []
        async for piece in rt.llm_stream(
            search_question, hits, rt.settings.api_key,
            rt.settings.llm_model, rt.settings.llm_base_url,
        ):
            pieces.append(piece)
            yield sse_frame("token", {"text": piece})

        elapsed = int((time.perf_counter() - started) * 1000)
        answer = "".join(pieces)
        await asyncio.to_thread(
            rt.registry.add_history, session_id, payload.question, answer, sources, elapsed
        )
        metrics.record_ask(result.strategy, False, rewrite.rewritten)
        log.info(json.dumps({
            "event": "ask", "request_id": request_id, "session": session_id,
            "strategy": result.strategy, "rewritten": rewrite.rewritten,
            "refused": False, "hits": len(hits), "elapsed_ms": elapsed,
            "chars": len(answer), "question": payload.question[:60],
        }, ensure_ascii=False))
        yield sse_frame("done", {"request_id": request_id, "refused": False,
                                 "elapsed_ms": elapsed})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/history", response_model=HistoryResponse)
async def history(request: Request, session_id: str, limit: int = 20) -> HistoryResponse:
    rt = runtime_of(request)
    items = rt.registry.history(session_id, limit=max(1, min(limit, 100)))
    return HistoryResponse(session_id=session_id, items=items)

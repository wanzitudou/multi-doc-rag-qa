"""问答路由：`POST /ask`（SSE 流式）+ `GET /history`（会话历史）。

SSE 的四个事件，顺序固定：
1. `hits`    —— 引用来源（在第一个 token 之前发出，前端可以先渲染"出处"），
                同时回报本次用的 `strategy`、是否 `reranked`、以及是否 `cached`（整段回答回放）
2. `token`   —— 一个或多个增量文本（参考 0~N 次）
3. `done`    —— 结束，带 `refused`、`elapsed_ms`、`cached`
异常情况不会中断流，而是把错误文本作为 token 发出去，客户端总能收到 `done`。
**客户端中途断开时不写历史**：宁可没有记录，也不让半截答案进历史（`/history` 里只应有完整回答）。

缓存分两层，都在答案不变的前提下才会命中：
- 查询向量缓存（`CachedEncoder`）：同句重复提问省掉一次 ~18ms 编码；
- 整段回答缓存（`AnswerCache`）：同问题 + 同策略 + 同知识库版本直接回放，
  把 1.6~1.8 秒的"等大模型"压到几十毫秒。键里带知识库版本，上传/删除文档后立刻失效。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

import rag_core as rag

from ..auth import require_api_key
from ..cache import AnswerCache, CachedAnswer
from ..schemas import AskRequest, HistoryResponse
from ._common import runtime_of, sse_frame

router = APIRouter(dependencies=[Depends(require_api_key)])
log = logging.getLogger("rag.ask")

REPLAY_PIECE = 48        # 回放时每帧的字符数：保持"逐字出现"的观感，又不至于 200 帧


@router.post("/ask")
async def ask(payload: AskRequest, request: Request) -> StreamingResponse:
    rt = runtime_of(request)
    started = time.perf_counter()
    session_id = payload.session_id or "default"
    request_id = uuid.uuid4().hex[:8]
    metrics = request.app.state.metrics
    strategy = payload.strategy or rt.settings.retrieval_strategy

    # 多轮记忆：把"那它呢"改写成独立问题再检索（无历史/自足/关开关/失败都原样返回）。
    rewrite = await rt.rewrite(session_id, payload.question)
    search_question = rewrite.question

    cache_key = None
    cached: CachedAnswer | None = None
    if rt.settings.answer_cache_enabled:
        cache_key = AnswerCache.make_key(
            search_question, strategy, payload.top_k, rt.settings.min_score,
            rt.kb_version, rt.config_signature,
        )
        cached = rt.answer_cache.get(cache_key)

    # ---------------- 缓存命中：直接回放，不检索、不调用大模型 ----------------
    if cached is not None:
        async def replay_stream() -> AsyncIterator[str]:
            yield sse_frame("hits", {
                "request_id": request_id,
                "question": payload.question,
                "search_question": search_question,
                "rewritten": rewrite.rewritten,
                "refused": cached.refused,
                "strategy": strategy,
                "reranked": False,
                "cached": True,
                "sources": cached.sources,
            })
            for i in range(0, len(cached.text), REPLAY_PIECE):
                yield sse_frame("token", {"text": cached.text[i:i + REPLAY_PIECE]})

            elapsed = int((time.perf_counter() - started) * 1000)
            await asyncio.to_thread(
                rt.registry.add_history, session_id, payload.question,
                cached.text, cached.sources, elapsed,
            )
            metrics.record_ask(strategy, cached.refused, rewrite.rewritten, cached=True)
            log.info(json.dumps({
                "event": "ask", "request_id": request_id, "session": session_id,
                "strategy": strategy, "rewritten": rewrite.rewritten,
                "refused": cached.refused, "hits": len(cached.sources),
                "elapsed_ms": elapsed, "cached": True,
                "question": payload.question[:60],
            }, ensure_ascii=False))
            yield sse_frame("done", {"request_id": request_id, "refused": cached.refused,
                                     "elapsed_ms": elapsed, "cached": True})

        return StreamingResponse(
            replay_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ---------------- 未命中：正常检索 + 生成 ----------------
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
            "cached": False,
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
            if cache_key:
                rt.answer_cache.put(cache_key, CachedAnswer(text, sources, True))
            metrics.record_ask(result.strategy, True, rewrite.rewritten)
            log.info(json.dumps({
                "event": "ask", "request_id": request_id, "session": session_id,
                "strategy": result.strategy, "rewritten": rewrite.rewritten,
                "refused": True, "hits": len(hits), "elapsed_ms": elapsed,
                "cached": False, "question": payload.question[:60],
            }, ensure_ascii=False))
            yield sse_frame("done", {"request_id": request_id, "refused": True,
                                     "elapsed_ms": elapsed, "cached": False})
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
        if cache_key:
            rt.answer_cache.put(cache_key, CachedAnswer(answer, sources, False))
        metrics.record_ask(result.strategy, False, rewrite.rewritten)
        log.info(json.dumps({
            "event": "ask", "request_id": request_id, "session": session_id,
            "strategy": result.strategy, "rewritten": rewrite.rewritten,
            "refused": False, "hits": len(hits), "elapsed_ms": elapsed,
            "cached": False, "chars": len(answer), "question": payload.question[:60],
        }, ensure_ascii=False))
        yield sse_frame("done", {"request_id": request_id, "refused": False,
                                 "elapsed_ms": elapsed, "cached": False})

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

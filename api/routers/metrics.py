"""可观测性路由：`/metrics`（JSON 或 Prometheus 文本）。

`/health` 回答"活着吗"，`/metrics` 回答"现在什么状态"：
QPS、p50/p95/p99、拒答率、按策略的调用分布。两个都**不鉴权**——
探针与监控挂掉比多暴露几个数字更糟；真要收紧，就把它挪到内网或加一层反代。
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

router = APIRouter()


def _with_cache(request: Request) -> dict:
    """把编码缓存命中率并进指标：它决定"检索快"是真快还是缓存命中。"""
    data = request.app.state.metrics.snapshot()
    encoder = getattr(request.app.state.runtime, "encoder", None)
    if hasattr(encoder, "stats"):
        data["embed_cache"] = encoder.stats()
    return data


@router.get("/metrics")
async def metrics(request: Request, format: str = "json"):
    if format == "prometheus":
        data = _with_cache(request)
        lines = request.app.state.metrics.prometheus().splitlines()
        cache = data.get("embed_cache")
        if cache:
            lines += [
                "# HELP rag_embed_cache_hit_rate 查询向量缓存命中率",
                "# TYPE rag_embed_cache_hit_rate gauge",
                f"rag_embed_cache_hit_rate {cache['hit_rate']}",
            ]
        return PlainTextResponse("\n".join(lines) + "\n",
                                 media_type="text/plain; version=0.0.4")
    return _with_cache(request)

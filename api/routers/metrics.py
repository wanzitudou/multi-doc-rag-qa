"""可观测性路由：`/metrics`（JSON 或 Prometheus 文本）。

`/health` 回答"活着吗"，`/metrics` 回答"现在什么状态"：
QPS、p50/p95/p99、拒答率、按策略的调用分布。两个都**不鉴权**——
探针与监控挂掉比多暴露几个数字更糟；真要收紧，就把它挪到内网或加一层反代。
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

router = APIRouter()


@router.get("/metrics")
async def metrics(request: Request, format: str = "json"):
    snapshot = request.app.state.metrics
    if format == "prometheus":
        return PlainTextResponse(snapshot.prometheus(), media_type="text/plain; version=0.0.4")
    return snapshot.snapshot()

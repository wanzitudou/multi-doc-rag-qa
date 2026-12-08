"""健康检查：给 Docker healthcheck 与人工排查用。"""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..schemas import HealthResponse
from ..version import __version__
from ._common import runtime_of

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """能返回 200 就说明：进程活着、模型加载过、向量库能读。

    `chunks` 是"当前内存索引里的片段数"，重启容器后这个数字不变，
    就证明落盘生效了——这是验收标准里最容易被跳过的一条。
    """
    rt = runtime_of(request)
    return HealthResponse(
        status="ok",
        chunks=rt.chunks,
        model=rt.settings.embed_model,
        collection=rt.settings.collection,
        version=__version__,
    )

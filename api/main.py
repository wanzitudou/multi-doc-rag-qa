"""FastAPI 应用入口。

`uvicorn api.main:app --port 8000` 启动。

`create_app(runtime_factory=...)` 允许测试直接注入假模型 / 假 LLM：
测试不需要 95MB 向量权重，也不需要真 API Key，因此 CI 里 1 分钟能跑完。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import chat, docs, health
from .runtime import Runtime, build_runtime
from .settings import Settings, load_settings
from .version import __version__

log = logging.getLogger("rag.api")


def create_app(
    runtime_factory: Callable[[], Runtime] | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    make_runtime = runtime_factory or (lambda: build_runtime(cfg))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 模型加载放在启动阶段：起得来就说明依赖和磁盘都正常，起不来直接失败，
        # 而不是等第一个请求才 500。
        log.info("初始化运行时：模型=%s 知识库=%s", cfg.embed_model, cfg.knowledge_dir)
        app.state.runtime = make_runtime()
        log.info("就绪：%d 个片段写入索引", app.state.runtime.chunks)
        yield

    app = FastAPI(
        title="多文档智能问答 API",
        version=__version__,
        description="手写检索内核（切块 / 余弦 / 拒答）+ Chroma 落盘 + 增量更新",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],        # 演示阶段放开；上生产前应收窄到具体域名（第四阶段）
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    for module in (health, docs, chat):
        app.include_router(module.router)

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {"service": "multi-doc-rag-qa", "docs": "/docs", "health": "/health"}

    return app


app = create_app()

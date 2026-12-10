"""FastAPI 应用入口。

`uvicorn api.main:app --port 8000` 启动。

`create_app(runtime_factory=...)` 允许测试直接注入假模型 / 假 LLM：
测试不需要 95MB 向量权重，也不需要真 API Key，因此 CI 里 1 分钟能跑完。

第四阶段补的三件事都在这里挂载：
- 鉴权/限流（`app.state.guard`，路由层用 `Depends(require_api_key)`）
- 请求指标（中间件记录耗时/状态码，问域指标由 /ask 自己记）
- `/metrics`（JSON 或 Prometheus 文本）
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .auth import KeyGuard
from .metrics import Metrics
from .routers import chat, docs, health, metrics
from .runtime import Runtime, build_runtime
from .settings import Settings, load_settings
from .version import __version__

log = logging.getLogger("rag.api")


def _setup_logging(level: str | None = None) -> None:
    """给 `rag.*` 装一个"原样输出"的 handler。

    为什么需要：uvicorn 只配置它自己的 logger，业务日志（rag.api / rag.ask）
    默认没有 handler，INFO 会被直接丢掉——日志写了但看不见，比没写更糟。
    格式化器故意只输出 message：我们打的就是一行 JSON，方便 Loki/ES 直接收。
    保留 propagate=True，pytest 的 caplog 才抓得到（测试里要断言日志内容）。
    """
    package = logging.getLogger("rag")
    if not any(getattr(h, "_rag_json", False) for h in package.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._rag_json = True          # type: ignore[attr-defined]
        package.addHandler(handler)
    package.setLevel((level or os.getenv("LOG_LEVEL", "INFO")).upper())


def create_app(
    runtime_factory: Callable[[], Runtime] | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    _setup_logging()
    make_runtime = runtime_factory or (lambda: build_runtime(cfg))
    guard = KeyGuard(cfg.api_keys, cfg.rate_limit_rps, cfg.rate_limit_burst)
    metrics_registry = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 模型加载放在启动阶段：起得来就说明依赖和磁盘都正常，起不来直接失败，
        # 而不是等第一个请求才 500。
        app.state.settings = cfg
        app.state.guard = guard
        app.state.metrics = metrics_registry
        if guard.enabled:
            log.info("已启用鉴权：%d 个 Key，限流 %.1f rps（burst %d）",
                     len(cfg.api_keys), cfg.rate_limit_rps, cfg.rate_limit_burst)
        else:
            log.warning("未配置 API_KEYS：/ask 与 /upload 对任何人开放（仅适合本地/演示）")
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
    # 中间件顺序与注册顺序相反：后注册的更靠内。这里只有一个，无歧义。
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],        # 演示阶段放开；生产应改成具体域名
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def record_metrics(request: Request, call_next):
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            metrics_registry.record_request(request.url.path, 500,
                                            (time.perf_counter() - started) * 1000)
            raise
        metrics_registry.record_request(request.url.path, response.status_code,
                                        (time.perf_counter() - started) * 1000)
        return response

    for module in (health, metrics, docs, chat):
        app.include_router(module.router)

    @app.get("/", include_in_schema=False)
    async def root() -> dict:
        return {
            "service": "multi-doc-rag-qa",
            "docs": "/docs",
            "health": "/health",
            "metrics": "/metrics",
            "auth": "required" if guard.enabled else "open",
        }

    return app


app = create_app()

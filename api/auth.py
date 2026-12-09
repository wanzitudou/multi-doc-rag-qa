"""鉴权与限流：一个 Key = 一个令牌桶。

为什么这么简：
- 演示和面试场景只有个位数调用方，不需要 JWT、不需要 OAuth、更不需要用户体系；
- 但"谁能调、调多快"必须能答上来，否则 `/ask` 就是个开放的钱包（每次调用都花 API 额度）。

三条约定：
1. `API_KEYS` 为空 → **不鉴权**（本地开发/线上演示的默认），启动日志会明确警告；
2. 鉴权只看 `X-API-Key` 头，不认 query 参数（URL 会进日志和 Referer，Key 不该出现在那）；
3. 限流是**每 Key 每接口路径**一个令牌桶，桶空返回 429 并带 `Retry-After`。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from fastapi import HTTPException, Request


@dataclass
class TokenBucket:
    """经典令牌桶：容量 burst，按 rate 每秒补充。线程安全（检索在线程池里跑）。"""

    rate: float
    burst: int
    tokens: float = field(default=0.0)
    updated_at: float = field(default_factory=time.monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self) -> None:
        self.tokens = float(self.burst)

    def take(self) -> tuple[bool, float]:
        """取一个令牌。返回 (是否拿到, 建议等待秒数)。"""
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.updated_at
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
            self.updated_at = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return True, 0.0
            missing = 1.0 - self.tokens
            return False, max(0.05, missing / self.rate)


class KeyGuard:
    """按 (key, path) 维护桶；未配置 Key 时整体放行。"""

    def __init__(self, keys: tuple[str, ...], rate: float, burst: int) -> None:
        self.keys = set(keys)
        self.rate = rate
        self.burst = burst
        self._buckets: dict[tuple[str, str], TokenBucket] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.keys)

    def _bucket(self, key: str, path: str) -> TokenBucket:
        with self._lock:
            bucket = self._buckets.get((key, path))
            if bucket is None:
                bucket = TokenBucket(rate=self.rate, burst=self.burst)
                self._buckets[(key, path)] = bucket
            return bucket

    def check_auth(self, key: str) -> None:
        """只校验身份，不消耗令牌。"""
        if not self.enabled:
            return
        if key not in self.keys:
            raise HTTPException(status_code=401, detail="无效或缺失的 X-API-Key")

    def check_rate(self, key: str, path: str) -> None:
        """只做限流（未开鉴权时按匿名桶限流也行）。"""
        if not self.enabled:
            return
        ok, retry_after = self._bucket(key, path).take()
        if not ok:
            raise HTTPException(
                status_code=429,
                detail="请求过于频繁，请稍后重试",
                headers={"Retry-After": f"{retry_after:.1f}"},
            )


def client_key(request: Request) -> str:
    """取 `X-API-Key`；没配置鉴权时返回占位名，便于日志里区分匿名调用。"""
    return request.headers.get("X-API-Key", "").strip() or "anonymous"


def require_api_key(request: Request) -> None:
    """FastAPI 依赖：既校验 Key，也按 Key+路径 限流。

    挂在 docs / chat 两个路由上；`/health`、`/metrics` 不挂——
    探针和监控不该因为没带 Key 就失败，这是刻意留的口子（README 里写明了）。
    """
    guard: KeyGuard = request.app.state.guard
    settings = request.app.state.settings
    key = client_key(request)
    guard.check_auth(key)
    if request.url.path in settings.rate_limited_paths:
        guard.check_rate(key, request.url.path)

"""进程内指标：够用、不引依赖。

为什么不上 Prometheus client：一个演示服务，`/metrics` 能给出 QPS、p95、拒答率就够了；
引入 prometheus_client 只是多一个依赖和多一层标签语义，收益不成比例。
（真要上监控，把 `snapshot()` 换成 prometheus_client 的 Gauge/Counter 即可，接口形状已经留好。）

三个刻意的设计：
1. **滑动窗口**：只统计最近 5 分钟，不保留全部历史（内存有界，且"当前状态"更有用）；
2. **分位数来自原始样本**：保留最多 5000 条耗时用于算 p50/p95/p99，比平均值诚实；
3. **线程安全**：检索在线程池里跑，记录与读取必须加锁。
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

WINDOW_SECONDS = 300
MAX_SAMPLES = 5000


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
    return ordered[idx]


@dataclass
class _Record:
    at: float
    path: str
    status: int
    elapsed_ms: float


class Metrics:
    def __init__(self) -> None:
        self.started_at = time.time()
        self._records: deque[_Record] = deque(maxlen=MAX_SAMPLES)
        self._lock = threading.Lock()
        # 领域计数（HTTP 层看不到的：拒答、策略、改写）
        self._ask_total = 0
        self._ask_refused = 0
        self._ask_rewritten = 0
        self._ask_cached = 0
        self._by_strategy: dict[str, int] = {}

    # ---------------- 写 ----------------
    def record_request(self, path: str, status: int, elapsed_ms: float) -> None:
        with self._lock:
            self._records.append(_Record(time.time(), path, status, elapsed_ms))

    def record_ask(self, strategy: str, refused: bool, rewritten: bool,
                   cached: bool = False) -> None:
        with self._lock:
            self._ask_total += 1
            self._ask_refused += int(refused)
            self._ask_rewritten += int(rewritten)
            self._ask_cached += int(cached)
            self._by_strategy[strategy] = self._by_strategy.get(strategy, 0) + 1

    # ---------------- 读 ----------------
    def snapshot(self, window_seconds: int = WINDOW_SECONDS) -> dict:
        now = time.time()
        with self._lock:
            records = [r for r in self._records if now - r.at <= window_seconds]
            ask_total, ask_refused = self._ask_total, self._ask_refused
            ask_rewritten, ask_cached = self._ask_rewritten, self._ask_cached
            by_strategy = dict(self._by_strategy)

        # 顶层分位数只统计 /ask：/health 是 1ms 级的探针，混进来会把 p95 稀释成"看起来很快"，
        # 掩盖真正要看的业务接口延迟。其它路径的 p95 在 by_path 里单独给。
        latencies = [r.elapsed_ms for r in records if r.path == "/ask"]
        by_path: dict[str, list[float]] = {}
        for record in records:
            by_path.setdefault(record.path, []).append(record.elapsed_ms)

        errors_4xx = sum(1 for r in records if 400 <= r.status < 500)
        errors_5xx = sum(1 for r in records if r.status >= 500)
        span = min(window_seconds, max(1.0, now - self.started_at))

        return {
            "uptime_s": round(now - self.started_at, 1),
            "window_s": window_seconds,
            "requests": len(records),
            "qps": round(len(records) / span, 2),
            "latency_ms": {
                "p50": round(_quantile(latencies, 0.50), 1),
                "p95": round(_quantile(latencies, 0.95), 1),
                "p99": round(_quantile(latencies, 0.99), 1),
                "max": round(max(latencies), 1) if latencies else 0.0,
            },
            "latency_scope": "/ask",
            "latency_scope": "/ask",
            "by_path": {
                path: {"count": len(values),
                       "p95": round(_quantile(values, 0.95), 1)}
                for path, values in sorted(by_path.items())
            },
            "ask": {
                "total": ask_total,
                "refused": ask_refused,
                "refusal_rate": round(ask_refused / ask_total, 3) if ask_total else 0.0,
                "rewritten": ask_rewritten,
                "served_from_cache": ask_cached,
                "by_strategy": by_strategy,
            },
            "errors": {"4xx": errors_4xx, "5xx": errors_5xx},
        }

    def prometheus(self, window_seconds: int = WINDOW_SECONDS) -> str:
        snap = self.snapshot(window_seconds)
        lines = [
            "# HELP rag_requests_total 窗口内 HTTP 请求数",
            "# TYPE rag_requests_total gauge",
            f"rag_requests_total {snap['requests']}",
            "# HELP rag_qps 窗口内平均 QPS",
            "# TYPE rag_qps gauge",
            f"rag_qps {snap['qps']}",
            "# HELP rag_request_duration_ms 请求耗时分位数（毫秒）",
            "# TYPE rag_request_duration_ms gauge",
        ]
        for q, key in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99")):
            lines.append(f'rag_request_duration_ms{{quantile="{q}"}} {snap["latency_ms"][key]}')
        lines += [
            "# HELP rag_ask_total 问答总数",
            "# TYPE rag_ask_total counter",
            f"rag_ask_total {snap['ask']['total']}",
            "# HELP rag_ask_refused_total 拒答总数",
            "# TYPE rag_ask_refused_total counter",
            f"rag_ask_refused_total {snap['ask']['refused']}",
            "# HELP rag_ask_refusal_rate 拒答率",
            "# TYPE rag_ask_refusal_rate gauge",
            f"rag_ask_refusal_rate {snap['ask']['refusal_rate']}",
        ]
        for strategy, count in snap["ask"]["by_strategy"].items():
            lines.append(f'rag_ask_total{{strategy="{strategy}"}} {count}')
        return "\n".join(lines) + "\n"

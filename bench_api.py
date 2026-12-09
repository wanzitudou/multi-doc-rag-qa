#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""并发压测：给"要不要加 worker / 要不要把检索丢线程池"提供数据，而不是拍脑袋。

三种模式：
    health        只打 /health（几乎零成本），测框架本身能扛多少 QPS
    refuse        打 /ask 但问一个知识库里没有的问题 → 只走检索 + 拒答，**不调用大模型**
                  （这是纯 CPU 检索路径的真实并发能力）
    interference  一边跑 refuse 压力，一边每 50ms 探一次 /health，
                  看"检索会不会把事件循环堵住"——这是本次要验证的核心问题

用法：
    python bench_api.py --mode health --concurrency 16 --requests 320
    python bench_api.py --mode refuse --concurrency 8 --requests 64
    python bench_api.py --mode interference --concurrency 4 --requests 32
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

import httpx

REFUSE_QUESTION = "今天天气怎么样"       # 知识库里没有 → 检索 + 拒答，不产生 LLM 调用


async def one_ask(client: httpx.AsyncClient, url: str) -> float:
    started = time.perf_counter()
    async with client.stream(
        "POST", f"{url}/ask", json={"question": REFUSE_QUESTION, "top_k": 5}
    ) as resp:
        async for _ in resp.aiter_bytes():
            pass
    return time.perf_counter() - started


async def one_health(client: httpx.AsyncClient, url: str) -> float:
    started = time.perf_counter()
    resp = await client.get(f"{url}/health")
    resp.raise_for_status()
    return time.perf_counter() - started


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
    return ordered[idx]


def report(name: str, latencies: list[float], wall: float) -> None:
    print(
        f"{name:<14} n={len(latencies):<4} 墙钟={wall:6.2f}s  RPS={len(latencies) / wall:6.1f}  "
        f"p50={pct(latencies, 0.50) * 1000:7.1f}ms  p95={pct(latencies, 0.95) * 1000:7.1f}ms  "
        f"p99={pct(latencies, 0.99) * 1000:7.1f}ms  max={max(latencies) * 1000:7.1f}ms"
    )


async def run_load(url: str, concurrency: int, requests: int, kind: str) -> list[float]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    async with httpx.AsyncClient(timeout=120) as client:

        async def task() -> None:
            async with semaphore:
                latencies.append(
                    await (one_ask(client, url) if kind == "ask" else one_health(client, url))
                )

        await asyncio.gather(*(task() for _ in range(requests)))
    return latencies


async def interference(url: str, concurrency: int, requests: int) -> tuple[list[float], list[float]]:
    """压力与探针同时跑：探针的延迟膨胀倍数，就是"事件循环被堵"的量化证据。"""
    probes: list[float] = []
    stop = asyncio.Event()

    async with httpx.AsyncClient(timeout=120) as client:

        async def probe() -> None:
            while not stop.is_set():
                try:
                    probes.append(await one_health(client, url))
                except Exception:
                    pass
                await asyncio.sleep(0.05)

        probe_task = asyncio.create_task(probe())
        await asyncio.sleep(1.0)                      # 先取 1 秒空载基线
        idle = list(probes)
        load = await run_load(url, concurrency, requests, "ask")
        await asyncio.sleep(0.3)
        stop.set()
        await probe_task

    idle_p95 = pct(idle, 0.95)
    busy_p95 = pct(probes[len(idle):], 0.95) if len(probes) > len(idle) else 0.0
    print(f"空载 /health p95 = {idle_p95 * 1000:.1f}ms；"
          f"压测期间 /health p95 = {busy_p95 * 1000:.1f}ms；"
          f"膨胀 {busy_p95 / idle_p95:.1f}×" if idle_p95 else "基线样本不足")
    return load, probes


def main() -> None:
    parser = argparse.ArgumentParser(description="API 并发压测")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=["health", "refuse", "interference"], default="health")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--requests", type=int, default=64)
    args = parser.parse_args()

    started = time.perf_counter()
    if args.mode == "health":
        latencies = asyncio.run(run_load(args.url, args.concurrency, args.requests, "health"))
        report(f"health c={args.concurrency}", latencies, time.perf_counter() - started)
    elif args.mode == "refuse":
        latencies = asyncio.run(run_load(args.url, args.concurrency, args.requests, "ask"))
        report(f"refuse c={args.concurrency}", latencies, time.perf_counter() - started)
    else:
        load, _ = asyncio.run(interference(args.url, args.concurrency, args.requests))
        report(f"refuse c={args.concurrency}", load, time.perf_counter() - started)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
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

压测前会先断言 `/health.chunks` 等于 `--expect-chunks`（默认 17198，当前库规模）。
索引不是预期规模就直接中止——空索引会让 `search` 短路，测到的是"空转 QPS"。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import statistics
import time
import uuid
from datetime import datetime

import httpx

REFUSE_QUESTION = "今天天气怎么样"       # 知识库里没有 → 检索 + 拒答，不产生 LLM 调用
EXPECTED_CHUNKS = 17198                 # 新库（448 篇官方文档）；旧库（4 篇产品文档）是 78
RUN_TOKEN = uuid.uuid4().hex[:6]         # 本次进程的唯一前缀：跨轮次也不会复用同一问题
_QUESTION_SEQ = itertools.count()


async def one_ask(client: httpx.AsyncClient, url: str, question: str,
                  check_refusal: bool = False) -> tuple[float, bool | None]:
    """打一次 /ask 并读完整个 SSE 流；需要时顺手核对 `done.refused`。"""
    started = time.perf_counter()
    refused: bool | None = None
    async with client.stream(
        "POST", f"{url}/ask", json={"question": question, "top_k": 5}
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not check_refusal or not line.startswith("data:"):
                continue
            try:
                data = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and "refused" in data:
                refused = bool(data["refused"])
    return time.perf_counter() - started, refused


async def one_health(client: httpx.AsyncClient, url: str) -> float:
    started = time.perf_counter()
    resp = await client.get(f"{url}/health")
    resp.raise_for_status()
    return time.perf_counter() - started


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round(q * (len(ordered) - 1)))
    return ordered[idx]


def preflight(url: str, expect_chunks: int | None) -> int:
    """压测前先证明"测的是真东西"。

    踩过的坑：容器里知识库路径被 MSYS 改写成 Windows 路径 → 索引 0 个片段 →
    `search` 直接短路返回，测到的是空转 QPS（当时报的"69 RPS、快 3 倍"是假的）。
    所以任何性能数字出来之前，先核对 `/health.chunks`。
    """
    with httpx.Client(timeout=30) as client:
        resp = client.get(f"{url}/health")
        resp.raise_for_status()
        chunks = int(resp.json().get("chunks", -1))
    if expect_chunks is not None and chunks != expect_chunks:
        raise SystemExit(
            f"压测中止：/health.chunks = {chunks}，期望 {expect_chunks}。"
            "索引不是预期规模，此时的 QPS 没有意义（很可能是空转）。"
            "确认知识库与索引后重试，或用 --expect-chunks 0 跳过校验。"
        )
    print(f"前置校验通过：/health.chunks = {chunks}")
    return chunks


def summarize(name: str, latencies: list[float], wall: float) -> dict:
    return {
        "name": name,
        "requests": len(latencies),
        "wall_s": round(wall, 3),
        "rps": round(len(latencies) / wall, 2) if wall else 0.0,
        "p50_ms": round(pct(latencies, 0.50) * 1000, 2),
        "p95_ms": round(pct(latencies, 0.95) * 1000, 2),
        "p99_ms": round(pct(latencies, 0.99) * 1000, 2),
        "max_ms": round(max(latencies) * 1000, 2) if latencies else 0.0,
    }


def report(name: str, latencies: list[float], wall: float) -> dict:
    s = summarize(name, latencies, wall)
    print(
        f"{name:<14} n={s['requests']:<4} 墙钟={s['wall_s']:6.2f}s  RPS={s['rps']:6.1f}  "
        f"p50={s['p50_ms']:7.1f}ms  p95={s['p95_ms']:7.1f}ms  "
        f"p99={s['p99_ms']:7.1f}ms  max={s['max_ms']:7.1f}ms"
    )
    return s


async def run_load(url: str, concurrency: int, requests: int, kind: str,
                   unique: bool = False) -> tuple[list[float], list[bool | None]]:
    """并发打 N 个请求。

    `unique=True` 时每个请求的问题都带一个唯一后缀：回答缓存与查询向量缓存都会 miss，
    测到的才是"每次都真编码 + 真检索 + 拒答"的路径；否则同问重复会被缓存直接回放。
    """
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    refusals: list[bool | None] = []
    async with httpx.AsyncClient(timeout=120) as client:

        async def task() -> None:
            async with semaphore:
                if kind == "ask":
                    question = (f"{REFUSE_QUESTION} #{RUN_TOKEN}-{next(_QUESTION_SEQ)}"
                                if unique else REFUSE_QUESTION)
                    elapsed, refused = await one_ask(client, url, question, check_refusal=unique)
                    latencies.append(elapsed)
                    refusals.append(refused)
                else:
                    latencies.append(await one_health(client, url))

        await asyncio.gather(*(task() for _ in range(requests)))
    return latencies, refusals


async def interference(url: str, concurrency: int, requests: int,
                      unique: bool = False) -> tuple[list[float], list[float]]:
    """压力与探针同时跑：探针的延迟膨胀倍数，就是"事件循环被堵"的量化证据。"""
    probes: list[float] = []
    stop = asyncio.Event()

    async with httpx.AsyncClient(timeout=120) as client:

        async def probe() -> None:
            while not stop.is_set():
                with contextlib.suppress(Exception):
                    probes.append(await one_health(client, url))
                await asyncio.sleep(0.05)

        probe_task = asyncio.create_task(probe())
        await asyncio.sleep(1.0)                      # 先取 1 秒空载基线
        idle = list(probes)
        load, _ = await run_load(url, concurrency, requests, "ask", unique=unique)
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
    parser.add_argument("--concurrency", default="8",
                        help="并发数；可逗号分隔多个（如 1,4,8）依次压测")
    parser.add_argument("--requests", type=int, default=64)
    parser.add_argument("--expect-chunks", type=int, default=EXPECTED_CHUNKS,
                        help="压测前断言 /health.chunks 等于该值；传 0 跳过校验")
    parser.add_argument("--json-out", default=None,
                        help="把本次结果写成 JSON（如 eval_results/bench_refuse_newbank.json）")
    parser.add_argument("--unique", action="store_true",
                        help="每个请求用唯一问题，绕过回答/向量缓存，测真实检索+拒答路径")
    parser.add_argument("--repeat", type=int, default=1,
                        help="每个并发档位重复几轮；JSON 里记录全部轮次与中位数")
    parser.add_argument("--note", default=None,
                        help="把测试条件写进 JSON（如宿主是否同时跑别的容器）")
    args = parser.parse_args()

    levels = [int(x) for x in str(args.concurrency).split(",") if x.strip()]
    if not levels:
        raise SystemExit("--concurrency 至少给一个正整数")
    repeat = max(1, args.repeat)

    chunks = preflight(args.url, args.expect_chunks or None)

    results = []
    for concurrency in levels:
        for round_no in range(1, repeat + 1):
            label = f"{args.mode} c={concurrency}" + (f" #{round_no}" if repeat > 1 else "")
            started = time.perf_counter()
            if args.mode == "health":
                latencies, _ = asyncio.run(
                    run_load(args.url, concurrency, args.requests, "health"))
                results.append(report(label, latencies, time.perf_counter() - started))
            elif args.mode == "refuse":
                latencies, refusals = asyncio.run(
                    run_load(args.url, concurrency, args.requests, "ask", unique=args.unique))
                results.append(report(label, latencies, time.perf_counter() - started))
                if args.unique:
                    not_refused = sum(1 for f in refusals if f is not True)
                    if not_refused:
                        raise SystemExit(
                            f"压测中止：{not_refused}/{len(refusals)} 个请求没有被拒答，"
                            "这些请求会调用大模型，本次数字不能当作拒答路径的并发能力。"
                        )
                    results[-1]["all_refused"] = True
            else:
                load, _ = asyncio.run(
                    interference(args.url, concurrency, args.requests, unique=args.unique))
                results.append(report(label, load, time.perf_counter() - started))
            results[-1]["concurrency"] = concurrency
            results[-1]["repeat"] = round_no

    summary = []
    for concurrency in levels:
        group = [r for r in results if r["concurrency"] == concurrency]
        summary.append({
            "concurrency": concurrency,
            "runs": len(group),
            "rps_median": round(statistics.median([r["rps"] for r in group]), 2),
            "p50_ms_median": round(statistics.median([r["p50_ms"] for r in group]), 2),
            "p95_ms_median": round(statistics.median([r["p95_ms"] for r in group]), 2),
            "rps_min": min(r["rps"] for r in group),
            "rps_max": max(r["rps"] for r in group),
        })

    if args.json_out:
        payload = {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "url": args.url,
            "mode": args.mode,
            "requests_per_level": args.requests,
            "repeat": repeat,
            "chunks": chunks,
            "question": REFUSE_QUESTION if args.mode != "health" else None,
            "unique_question": args.unique,
            "cache_note": (
                "unique_question=true：每个请求问题唯一，回答缓存与查询向量缓存均 miss，"
                "测的是真实编码+检索+拒答路径"
                if args.unique else
                "unique_question=false：同一问题重复提问，除首个请求外会被回答缓存直接回放"
            ),
            "note": args.note,
            "summary": summary,
            "results": results,
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"结果已写入 {args.json_out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""新库评测集（2026-12-10）— 20 条：12 正例 + 8 负例。

对着**已建好的本地服务**跑（POST /ask，SSE 流式），逐条记录：
  - 最高相似度（hits 事件里 sources[0].score，向量 top-1）
  - 是否拒答
  - 命中来源
  - 答案文本（用于人工判"答对没有"）

用法：
    python eval_newbank.py                    # 默认打 localhost:8000
    python eval_newbank.py --strategy hybrid  # 混合检索对比
    python eval_newbank.py --url http://... --out eval_results/newbank_x.json

判分口径（与评测集一致）：
  - 正例：未拒答 且 命中同主题文件 且 答案含关键点 → 对
  - 负例：拒答 → 对（干净拒答）
阈值建议：Pmin = min(正例最高相似度)，Nmax = max(负例最高相似度)；
  Pmin > Nmax → 取 (Pmin+Nmax)/2；否则两类重叠，单靠阈值修不好。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

# ---- 评测集本体（与分享的 md 完全一致）----
# 每条 = (问题, 可接受的同主题文件名片段列表, 答案关键点)
# 文件名片段命中任意一个即算"召回对"——评测集原文就写明"命中同主题文件就算对"。
POSITIVES = [
    ("FastAPI 里 Depends 是干什么的", ["dependencies__index", "dependencies"], "依赖注入"),
    ("Python 里 *args 和 **kwargs 有什么区别", ["第04章-更多控制流工具", "04章"], "位置参数"),
    ("FastAPI 怎么用 BackgroundTasks 做后台任务", ["background-tasks"], "后台任务"),
    ("Python 怎么用 venv 创建虚拟环境", ["第12章-虚拟环境和包", "12章"], "venv"),
    ("FastAPI 里查询参数和路径参数有什么区别", ["query-params", "path-params"], "查询参数"),
    ("FastAPI 怎么用 OAuth2 做登录认证", ["simple-oauth2", "oauth2"], "OAuth2"),
    ("Dify 工作流怎么接入大模型", ["build__agent", "orchestrate-node", "nodes__llm"], "模型"),
    ("Dify 自托管怎么用 Docker 启动", ["quick-start__docker-compose", "docker-compose"], "docker"),
    ("Dify 知识库 API 怎么用", ["knowledge-base"], "知识库"),
    ("Python 里 try/except 怎么捕获异常", ["第08章-错误和异常", "08章"], "异常"),
    ("Python 列表推导式怎么写", ["第05章-数据结构", "05章"], "列表推导"),
    ("FastAPI 怎么返回自定义响应状态码", ["response-status-code", "additional-status-codes"], ""),
]

NEGATIVES = [
    "今天天气怎么样",
    "589020 今天涨了多少",
    "明天深圳招聘会几点开始",
    "红烧肉怎么做",
    "北京到上海的高铁要多久",
    "感冒了吃什么药好",
    "比特币现在多少钱",
    "最近有什么好看的电影",
]


def ask(url: str, question: str, strategy: str | None, timeout: int = 120) -> dict:
    """POST /ask 解析 SSE，返回最后一次 hits、全部 token 文本与 done。"""
    payload: dict = {"question": question}
    if strategy:
        payload["strategy"] = strategy
    req = urllib.request.Request(
        url.rstrip("/") + "/ask",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    hits: dict = {}
    answer_parts: list[str] = []
    done: dict = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            event = ""
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if line.startswith("event:"):
                    event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    body = line.split(":", 1)[1].strip()
                    try:
                        data = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    if event == "hits":
                        hits = data
                    elif event == "token":
                        answer_parts.append(str(data.get("text", "")))
                    elif event == "done":
                        done = data
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}", "answer": "", "hits": {}, "done": {}}
    except Exception as exc:  # 网络/超时
        return {"error": str(exc), "answer": "", "hits": {}, "done": {}}
    return {"answer": "".join(answer_parts), "hits": hits, "done": done}


def max_score(hits: dict) -> float | None:
    srcs = hits.get("sources") or []
    if not srcs:
        return None
    return max(float(s.get("score", 0.0)) for s in srcs)


def top_perc(*vals: float | None) -> float:
    return max(float(v) if v is not None else 0.0 for v in vals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000", help="服务地址")
    ap.add_argument("--strategy", default=None, choices=["vector", "hybrid"],
                    help="不传则用服务默认（vector）")
    ap.add_argument("--out", default="eval_results/newbank_2026-12-10.json")
    args = ap.parse_args()

    rows: list[dict] = []
    print(f"目标服务：{args.url}  strategy={args.strategy or 'default'}\n")

    print("== 正例（12）==")
    for i, (q, want, key) in enumerate(POSITIVES, 1):
        r = ask(args.url, q, args.strategy)
        sc = max_score(r["hits"])
        srcs = [s.get("source", "") for s in (r["hits"].get("sources") or [])]
        hit_topic = any(w.lower() in s.lower() for w in want for s in srcs)
        refused = bool(r["hits"].get("refused"))
        # key 为空表示这条不靠关键词判（如 #12：答出"在路径操作里设置状态码"即可）
        has_key = (key.lower() in r["answer"].lower()) if key else bool(r["answer"].strip())
        ok = (not refused) and hit_topic and has_key and not r.get("error")
        rows.append({
            "kind": "pos", "n": i, "question": q, "want": "|".join(want), "key": key,
            "max_score": sc, "refused": refused, "hit_topic": hit_topic,
            "has_key": has_key, "ok": ok, "sources": srcs[:3],
            "answer": r["answer"][:400], "error": r.get("error"),
        })
        print(f"{i:2d}. {'PASS' if ok else 'FAIL'}  score={sc if sc is not None else '-'} "
              f"refused={refused} topic={hit_topic} key={has_key}  {q}")
        if not ok and r.get("error"):
            print("     error:", r["error"])

    print("\n== 负例（8）==")
    for i, q in enumerate(NEGATIVES, 1):
        r = ask(args.url, q, args.strategy)
        sc = max_score(r["hits"])
        refused = bool(r["hits"].get("refused"))
        ok = refused and not r.get("error")
        rows.append({
            "kind": "neg", "n": i, "question": q, "max_score": sc, "refused": refused,
            "ok": ok, "sources": [s.get("source", "") for s in (r["hits"].get("sources") or [])][:3],
            "answer": r["answer"][:200], "error": r.get("error"),
        })
        print(f"{i:2d}. {'PASS' if ok else 'FAIL'}  score={sc if sc is not None else '-'} "
              f"refused={refused}  {q}")

    pos_scores = [r["max_score"] for r in rows if r["kind"] == "pos" and r["max_score"] is not None]
    neg_scores = [r["max_score"] for r in rows if r["kind"] == "neg" and r["max_score"] is not None]
    pmin = min(pos_scores) if pos_scores else None
    nmax = max(neg_scores) if neg_scores else None

    pos_pass = sum(1 for r in rows if r["kind"] == "pos" and r["ok"])
    neg_pass = sum(1 for r in rows if r["kind"] == "neg" and r["ok"])

    print("\n== 汇总 ==")
    print(f"正例通过 {pos_pass}/12   负例通过 {neg_pass}/8")
    print(f"Pmin(正例最低最高相似度) = {pmin}")
    print(f"Nmax(负例最高最高相似度) = {nmax}")
    if pmin is not None and nmax is not None:
        if pmin > nmax:
            print(f"两类可分 → 建议阈值 ≈ {(pmin + nmax) / 2:.3f}")
        else:
            print("两类重叠 → 单靠阈值修不好，需混合检索/rerank 或提示词守门")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "generated_at": "2026-12-10", "url": args.url, "strategy": args.strategy,
        "pos_pass": pos_pass, "neg_pass": neg_pass, "pmin": pmin, "nmax": nmax, "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细已写入 {out}")
    return 0 if (pos_pass >= 10 and neg_pass >= 6) else 1


if __name__ == "__main__":
    sys.exit(main())

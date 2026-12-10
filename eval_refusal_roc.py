#!/usr/bin/env python
"""拒答阈值的 ROC 分析：把"取中点"换成"按业务目标选点"。

背景（`docs/adr/0002-refusal-threshold.md`）：
0.40 是早期 15 条评测评出的中点；扩到 50 条后正负样本分数**重叠**，
于是"阈值应该取多少"没有唯一正确答案，取决于业务更怕哪种错：

- 误拒（正样本被拒）：用户问得到答案却被回"没找到"，体验受损；
- 漏拒（负样本未被拒）：把无关片段喂给大模型，花钱且有幻觉风险。

这个脚本不猜，它把两种错误率随阈值的变化**画成表**，并给出：
1. 曲线下面积（AUC）——"这个分数到底能不能分开两类"；
2. 当前阈值 0.40 落在哪；
3. 在指定误拒率预算下，阈值能取到多少、对应漏拒率是多少。

用法：
    python eval_refusal_roc.py
    python eval_refusal_roc.py --max-false-reject 0.025
    python eval_refusal_roc.py --json-out eval_results/refusal_roc.json
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import rag_core as rag
from eval_retrieval_v5 import EVAL_SET, NEGATIVE


def collect_scores() -> tuple[list[float], list[float]]:
    """取每条问题的**向量 top-1 余弦**（不看阈值），正负样本分开。"""
    chunks = rag.load_chunks()
    model = rag.load_model()
    index = rag.build_index(chunks, model)

    pos, neg = [], []
    for question, _pattern, _doc in EVAL_SET:
        hits, _ = rag.search(question, index, top_k=1, min_score=0.0)
        pos.append(hits[0].score if hits else 0.0)
    for question in NEGATIVE:
        hits, _ = rag.search(question, index, top_k=1, min_score=0.0)
        neg.append(hits[0].score if hits else 0.0)
    return pos, neg


def sweep(pos: list[float], neg: list[float]) -> list[dict]:
    """枚举所有"会把某个样本翻转"的阈值，计算两条错误率。"""
    candidates = sorted({0.0, 1.0, *pos, *neg})
    rows = []
    for theta in candidates:
        false_reject = sum(1 for s in pos if s < theta) / len(pos)     # 正样本被拒
        leak = sum(1 for s in neg if s >= theta) / len(neg)            # 负样本没被拒
        accuracy = 1 - (false_reject * len(pos) + leak * len(neg)) / (len(pos) + len(neg))
        rows.append({
            "theta": round(theta, 4),
            "false_reject": round(false_reject, 4),
            "leak": round(leak, 4),
            "accuracy": round(accuracy, 4),
        })
    return rows


def auc(rows: list[dict]) -> float:
    """用梯形法对 (false_reject, 1 - leak) 积分，得到"分数区分两类"的能力。"""
    pts = sorted({(r["false_reject"], 1 - r["leak"]) for r in rows})
    area = 0.0
    for (x0, y0), (x1, y1) in pairwise(pts):      # 相邻配对
        area += (x1 - x0) * (y0 + y1) / 2
    return round(area, 4)


def pick(rows: list[dict], max_false_reject: float) -> dict:
    """在"误拒率不超过预算"的前提下，取漏拒率最低的点（同分时取更小的阈值，更省钱）。"""
    ok = [r for r in rows if r["false_reject"] <= max_false_reject + 1e-9]
    if not ok:
        return {"theta": 0.0, "false_reject": 0.0, "leak": 1.0, "accuracy": 0.0}
    return min(ok, key=lambda r: (r["leak"], r["theta"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="拒答阈值 ROC 分析")
    parser.add_argument("--max-false-reject", type=float, default=0.025,
                        help="允许的误拒率（正样本被拒的比例），默认 2.5%%（50 条里 1 条）")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    started = time.perf_counter()
    pos, neg = collect_scores()
    rows = sweep(pos, neg)
    area = auc(rows)
    chosen = pick(rows, args.max_false_reject)
    current = min(rows, key=lambda r: abs(r["theta"] - rag.DEFAULT_MIN_SCORE))

    print(f"样本：正 {len(pos)} / 负 {len(neg)}；耗时 {time.perf_counter() - started:.1f}s")
    print(f"正样本分数范围 {min(pos):.3f}~{max(pos):.3f}；"
          f"负样本分数范围 {min(neg):.3f}~{max(neg):.3f}")
    print(f"\nAUC = {area:.4f}（1.0 表示分数能完美分开两类，0.5 等于瞎猜）\n")

    print(f"{'阈值':>6}{'误拒率':>10}{'漏拒率':>10}{'准确率':>10}")
    interesting = [r for r in rows if 0.30 <= r["theta"] <= 0.70]
    for r in interesting:
        mark = "  ← 当前" if r is current else ("  ← 推荐" if r is chosen else "")
        print(f"{r['theta']:>6.2f}{r['false_reject'] * 100:>9.1f}%{r['leak'] * 100:>9.1f}%"
              f"{r['accuracy'] * 100:>9.1f}%{mark}")

    print(f"\n当前阈值 {rag.DEFAULT_MIN_SCORE:.2f}：误拒 {current['false_reject'] * 100:.1f}%、"
          f"漏拒 {current['leak'] * 100:.1f}%、准确率 {current['accuracy'] * 100:.1f}%")
    print(f"在误拒 ≤ {args.max_false_reject * 100:.1f}% 的约束下，推荐阈值 "
          f"{chosen['theta']:.2f}（漏拒 {chosen['leak'] * 100:.1f}%、"
          f"准确率 {chosen['accuracy'] * 100:.1f}%）")

    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "n_positive": len(pos), "n_negative": len(neg), "auc": area,
            "current": {"theta": rag.DEFAULT_MIN_SCORE, **current},
            "recommended": {"theta": chosen["theta"], **chosen},
            "curve": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n曲线已写入 {path}")


if __name__ == "__main__":
    main()

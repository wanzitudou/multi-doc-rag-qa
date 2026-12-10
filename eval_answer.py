#!/usr/bin/env python
"""答案级评测 + 失败归因：把"检索对不对"和"答得对不对"分开量。

为什么需要（`docs/adr/0005-evaluation.md`）：
- 检索指标全绿 ≠ 答案对：片段找对了，模型照样可能漏条件、说错数字、引用错来源；
- 只看总分看不出问题在哪：把失败分成「没召回 / 排后 / 生成漏事实 / 引用没支撑 / 误拒 / 漏拒」，
  才知道该改检索、改重排还是改 Prompt。

两层指标：
1. **检索层**（免费，随时可跑）：facts 出现在 top-k 的哪一位；拒答是否正确；
2. **答案层**（要调大模型，有缓存）：关键事实覆盖率、引用是否有原文支撑。

失败归因（每条题只给一个主因，按顺序判定）：
    false_refuse → retrieval_miss → ranking → generation → ok
    拒答题单独判：leak / ok

用法：
    python eval_answer.py --no-llm            # 只跑检索层与拒答边界，零成本
    python eval_answer.py                     # 加跑答案层（答案有缓存，重复跑不花钱）
    python eval_answer.py --sample 30 --seed 7
    python eval_answer.py --json-out eval_results/answer_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import rag_core as rag
from eval_bank import BANK, Item

CACHE_PATH = Path("eval_results/answer_cache.json")
CITE_RE = re.compile(r"\[(\d+)\]")


# ---------------------------------------------------------------- 检索层
def fact_rank(item: Item, hits) -> int | None:
    """facts 第一次出现在第几条命中里（从 1 开始）；没有则 None。"""
    for rank, hit in enumerate(hits, start=1):
        for fact in item.facts:
            if re.search(fact, hit.chunk.text):
                return rank
    return None


# ---------------------------------------------------------------- 生成（带缓存）
def _cache_key(question: str, hits, strategy: str, top_k: int) -> str:
    raw = "|".join([question, strategy, str(top_k),
                    *(h.chunk.source + "#" + str(h.chunk.index) for h in hits)])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        try:
            return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_answer(question: str, hits, cache: dict) -> tuple[str, bool]:
    """返回 (答案, 是否命中缓存)。温度固定 0，保证评测可复现。"""
    key = _cache_key(question, hits, "vector", len(hits))
    if key in cache:
        return cache[key], True

    api_key = rag.api_key_from_env()
    if not api_key:
        raise SystemExit("需要 DEEPSEEK_API_KEY 才能跑答案层；或加 --no-llm 只跑检索层")

    import requests

    payload = {
        "model": rag.DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": rag.build_prompt(question, hits)}],
        "temperature": 0.0,
    }
    resp = requests.post(rag.DEEPSEEK_URL,
                         headers={"Authorization": f"Bearer {api_key}",
                                  "Content-Type": "application/json"},
                         json=payload, timeout=rag.REQUEST_TIMEOUT)
    if resp.status_code != 200:
        raise SystemExit(f"生成失败 {resp.status_code}: {resp.text[:200]}")
    answer = resp.json()["choices"][0]["message"]["content"].strip()
    cache[key] = answer
    return answer, False


# ---------------------------------------------------------------- 单题评测
def evaluate_item(item: Item, index: rag.Index, top_k: int, min_score: float,
                  use_llm: bool, cache: dict) -> dict:
    hits, refused = rag.search(item.question, index, top_k=top_k, min_score=min_score)
    result: dict = {
        "question": item.question, "qtype": item.qtype, "difficulty": item.difficulty,
        "source": item.source, "should_refuse": item.should_refuse,
        "refused": refused, "hits": len(hits),
    }

    # ---- 拒答题 ----
    if item.should_refuse:
        result["failure"] = "leak" if not refused else "ok"
        result["top1_score"] = round(hits[0].score, 4) if hits else 0.0
        return result

    # ---- 可答题 ----
    rank = fact_rank(item, hits)
    result["fact_rank"] = rank
    result["top1_score"] = round(hits[0].score, 4) if hits else 0.0

    if refused:
        result["failure"] = "false_refuse"
        return result
    if rank is None:
        result["failure"] = "retrieval_miss"
        return result
    if rank > 1:
        result["failure"] = "ranking"
    else:
        result["failure"] = "ok"

    if use_llm:
        answer, cached = generate_answer(item.question, hits, cache)
        covered = [f for f in item.facts if re.search(f, answer)]
        result["answer_cached"] = cached
        result["fact_coverage"] = round(len(covered) / len(item.facts), 3)

        # 引用支撑：答案里出现的 [n] 对应片段必须真的含有某个关键事实
        cited = {int(n) for n in CITE_RE.findall(answer)}
        grounded = total = 0
        for n in sorted(cited):
            if 1 <= n <= len(hits):
                total += 1
                if any(re.search(f, hits[n - 1].chunk.text) for f in item.facts):
                    grounded += 1
        result["citations"] = total
        result["grounded_citations"] = grounded

        if not covered and result["failure"] == "ok":
            result["failure"] = "generation"
        if covered and total and grounded == 0:
            result["citation_warning"] = True
    return result


# ---------------------------------------------------------------- 汇总
def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if not r["should_refuse"]]
    refusable = [r for r in rows if r["should_refuse"]]

    def hit_at(k: int) -> float:
        if not answerable:
            return 0.0
        return round(sum(1 for r in answerable if r.get("fact_rank") and r["fact_rank"] <= k)
                     / len(answerable), 4)

    with_answer = [r for r in answerable if "fact_coverage" in r]
    failures = Counter(r["failure"] for r in rows)
    by_type: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_type[r["qtype"]][r["failure"]] += 1

    return {
        "n": len(rows),
        "retrieval": {
            "hit@1": hit_at(1), "hit@3": hit_at(3), "hit@5": hit_at(5),
            "n_answerable": len(answerable),
        },
        "refusal": {
            "recall_on_should_refuse": round(
                sum(1 for r in refusable if r["refused"]) / max(1, len(refusable)), 4),
            "false_refuse_rate": round(
                sum(1 for r in answerable if r["failure"] == "false_refuse")
                / max(1, len(answerable)), 4),
        },
        "answer": {
            "n_evaluated": len(with_answer),
            "fact_coverage": round(
                sum(r["fact_coverage"] for r in with_answer) / max(1, len(with_answer)), 4),
            "grounded_citation_rate": round(
                sum(r["grounded_citations"] for r in with_answer)
                / max(1, sum(r["citations"] for r in with_answer)), 4),
        },
        "failures": dict(failures),
        "by_qtype": {k: dict(v) for k, v in by_type.items()},
    }


def print_report(summary: dict, rows: list[dict], elapsed: float) -> None:
    r, f, a = summary["retrieval"], summary["refusal"], summary["answer"]
    print(f"\n题数 {summary['n']}（可答 {r['n_answerable']}），耗时 {elapsed:.1f}s")
    print(f"检索层：hit@1 {r['hit@1'] * 100:.1f}%  hit@3 {r['hit@3'] * 100:.1f}%  "
          f"hit@5 {r['hit@5'] * 100:.1f}%")
    print(f"拒答层：应拒答里拒掉 {f['recall_on_should_refuse'] * 100:.1f}%；"
          f"可答题被误拒 {f['false_refuse_rate'] * 100:.1f}%")
    if a["n_evaluated"]:
        print(f"答案层（{a['n_evaluated']} 条）：关键事实覆盖率 {a['fact_coverage'] * 100:.1f}%；"
              f"引用有原文支撑 {a['grounded_citation_rate'] * 100:.1f}%")

    print("\n失败归因（主因，按判定顺序）：")
    for name, count in sorted(summary["failures"].items(), key=lambda kv: -kv[1]):
        print(f"  {name:<16}{count:>4}")

    print("\n按题型看失败：")
    for qtype, counter in sorted(summary["by_qtype"].items()):
        detail = "  ".join(f"{k}={v}" for k, v in sorted(counter.items(), key=lambda kv: -kv[1]))
        print(f"  {qtype:<12}{detail}")

    worst = [r for r in rows if r["failure"] not in ("ok",)][:8]
    if worst:
        print("\n最该看的失败样例：")
        for r in worst:
            print(f"  [{r['failure']}] {r['question']}（{r['qtype']}/{r['difficulty']}）")


def main() -> None:
    parser = argparse.ArgumentParser(description="答案级评测 + 失败归因")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=rag.DEFAULT_MIN_SCORE)
    parser.add_argument("--sample", type=int, default=0, help="只跑 N 条（0 = 全量）")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-llm", action="store_true", help="只跑检索层与拒答边界")
    parser.add_argument("--json-out", default="eval_results/answer_eval.json")
    args = parser.parse_args()

    items = list(BANK)
    if args.sample:
        random.Random(args.seed).shuffle(items)
        items = items[: args.sample]

    started = time.perf_counter()
    model = rag.load_model()
    index = rag.build_index(rag.load_chunks(), model)
    cache = _load_cache()

    rows = [evaluate_item(i, index, args.top_k, args.min_score, not args.no_llm, cache)
            for i in items]
    _save_cache(cache)

    summary = summarize(rows)
    print_report(summary, rows, time.perf_counter() - started)

    if args.json_out:
        path = Path(args.json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"params": {"top_k": args.top_k, "min_score": args.min_score,
                                              "llm": not args.no_llm},
                                   "summary": summary, "rows": rows},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n明细已写入 {path}")


if __name__ == "__main__":
    main()

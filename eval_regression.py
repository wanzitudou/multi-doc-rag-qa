#!/usr/bin/env python
"""第三阶段：50 条固定回归。

它解决的问题：`eval_retrieval_v5.py` 只是"能跑一次评测"，跑完靠人眼看数字。
一旦改了切块、阈值、策略，没有任何东西会拦住"这次比上次差"。

这个脚本做三件事：
1. 跑固定 50 条（40 正 + 10 负，见 eval_retrieval_v5.EVAL_SET），按策略分别出指标；
2. 与 `eval_results/baseline.json` 比对，超出容差就 **exit 1**（可以直接当 CI 门禁/提交前检查）；
3. 打印"哪几条从命中变成不命中"，定位退化比看总分有用。

用法：
    python eval_regression.py                      # 比对基线（推荐每次都跑）
    python eval_regression.py --update-baseline    # 确认变好后更新基线
    python eval_regression.py --strategies vector  # 只跑一种策略
    python eval_regression.py --with-rerank        # 额外跑 LLM rerank（花钱，默认不跑）
    python eval_regression.py --selftest           # CI 用：假编码器，验证脚本本身没坏
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASELINE_PATH = Path("eval_results/baseline.json")
REPORT_DIR = Path("eval_results")

# 容差怎么定：50 条里 1 条 = 2 个百分点。允许"错 1 条"的抖动，
# 但 MRR 更敏感，给 0.02；拒答数量允许少 1 条（负样本只有 10 条）。
TOLERANCE = {"hit@1": 0.025, "hit@3": 0.025, "hit@5": 0.025, "mrr@5": 0.02}
REFUSAL_TOLERANCE = 1


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


# ---------------- 真模型路径 ----------------
def build_real_index():
    import rag_core as rag

    chunks = rag.load_chunks()
    if not chunks:
        raise SystemExit("knowledge_base/ 里没有可用文档")
    model = rag.load_model()
    embeddings = model.encode(
        [c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False
    )
    return rag.Index(model=model, chunks=chunks, embeddings=embeddings)


def run_strategy(index, strategy: str, top_k: int, min_score: float) -> dict:
    import hybrid_retrieval as hybrid
    from eval_retrieval_v5 import evaluate, make_retriever

    bm25 = hybrid.build_bm25(index.chunks) if strategy == "hybrid" else None
    retrieve = make_retriever(index, strategy, bm25_index=bm25)
    report = evaluate(index, top_k=top_k, min_score=min_score,
                      retrieve=retrieve, retriever_name=strategy)
    report["params"]["strategy"] = strategy
    return report


def run_rerank(index, top_k: int, min_score: float) -> dict:
    """LLM rerank 作为"后处理"评测：先在向量结果上重排，再算指标。"""
    import llm_rerank
    import rag_core as rag
    from eval_retrieval_v5 import evaluate

    api_key = rag.api_key_from_env()

    def retrieve(question: str, k: int, floor: float):
        hits, refused = rag.search(question, index, top_k=k, min_score=floor)
        if refused or not hits:
            return hits, refused
        outcome = llm_rerank.rerank(question, hits, api_key, model=rag.DEEPSEEK_MODEL)
        if outcome.answerable is False:
            return outcome.hits, True
        return outcome.hits, refused

    report = evaluate(index, top_k=top_k, min_score=min_score,
                      retrieve=retrieve, retriever_name="vector+rerank")
    report["params"]["strategy"] = "vector+rerank"
    return report


# ---------------- 比对 ----------------
def summarize(report: dict) -> dict:
    return {
        "hit@1": round(report["overall"]["hit@1"], 4),
        "hit@3": round(report["overall"]["hit@3"], 4),
        "hit@5": round(report["overall"]["hit@5"], 4),
        "mrr@5": round(report["overall"]["mrr@5"], 4),
        "neg_refused": report["refusal"]["neg_refused"],
        "pos_refused": report["refusal"]["pos_refused"],
        "ranks": {d["question"]: d["rank"] for d in report["positive_details"]},
    }


def compare(strategy: str, current: dict, baseline: dict | None) -> list[str]:
    """返回问题列表；空列表表示通过。"""
    if baseline is None:
        return [f"{strategy}: 基线里没有这个策略，无法比对（用 --update-baseline 写入）"]

    problems: list[str] = []
    for key, tolerance in TOLERANCE.items():
        now, base = current[key], baseline[key]
        if now < base - tolerance:
            problems.append(
                f"{strategy}.{key} 退化：{pct(base)} → {pct(now)}（容差 {tolerance * 100:.1f}pp）"
            )
    base_refused = baseline["neg_refused"]
    if current["neg_refused"] < base_refused - REFUSAL_TOLERANCE:
        problems.append(
            f"{strategy}.neg_refused 退化：{base_refused} → {current['neg_refused']} "
            f"（容差 {REFUSAL_TOLERANCE}）"
        )
    # 误拒也要盯：把阈值调高会让漏拒变少，但可能开始拒绝正常问题。
    # 这条是 ROC 分析（eval_refusal_roc.py）逼出来的——只盯漏拒会奖励"过度拒答"。
    base_pos_refused = baseline.get("pos_refused", 0)
    if current["pos_refused"] > base_pos_refused + REFUSAL_TOLERANCE:
        problems.append(
            f"{strategy}.pos_refused 退化：{base_pos_refused} → {current['pos_refused']} "
            f"（容差 +{REFUSAL_TOLERANCE}）"
        )
    return problems


def drift(strategy: str, current: dict, baseline: dict) -> list[str]:
    """逐题比对：上次进了 top-5、这次没进，或者反过来（变好也值得看一眼）。"""
    old = baseline.get("ranks", {})
    lines = []
    for question, rank in current["ranks"].items():
        before = old.get(question)
        if before is None:
            continue
        was_ok = before is not None and before <= 5
        now_ok = rank is not None and rank <= 5
        if was_ok and not now_ok:
            lines.append(f"  ↓ [{strategy}] {question}：rank {before} → 未命中")
        elif not was_ok and now_ok:
            lines.append(f"  ↑ [{strategy}] {question}：未命中 → rank {rank}")
    return lines


def print_table(rows: list[tuple[str, dict]]) -> None:
    print(f"{'策略':<16}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}{'拒答':>8}{'误拒':>8}")
    for name, item in rows:
        print(
            f"{name:<16}{pct(item['hit@1']):>8}{pct(item['hit@3']):>8}{pct(item['hit@5']):>8}"
            f"{item['mrr@5']:>8.3f}{item['neg_refused']:>8}{item['pos_refused']:>8}"
        )


# ---------------- 自检（CI） ----------------
def selftest() -> int:
    """不下载模型、不连外网：用假编码器 + 小语料把整条回归链路跑一遍。"""
    import zlib

    import numpy as np

    import rag_core as rag

    class FakeEncoder:
        dim = 32

        def encode(self, texts, normalize_embeddings=False, show_progress_bar=False, **kw):
            out = []
            for text in texts:
                vec = np.zeros(self.dim, dtype=np.float32)
                for i in range(len(text) - 1):
                    vec[zlib.crc32(text[i:i + 2].encode()) % self.dim] += 1.0
                norm = float(np.linalg.norm(vec))
                out.append(vec / norm if norm else vec)
            return np.stack(out)

    encoder = FakeEncoder()
    chunks = [
        rag.Chunk(text="电池标称续航 45 天，充满约 4.5 小时。", source="手册.txt", index=0),
        rag.Chunk(text="IPX7 防水，可在一米深水中浸泡三十秒。", source="手册.txt", index=1),
        rag.Chunk(text="刷头建议每 3 个月更换，约 540 次。", source="问答.txt", index=0),
    ]
    index = rag.Index(model=encoder, chunks=chunks,
                      embeddings=encoder.encode([c.text for c in chunks],
                                                normalize_embeddings=True))

    results = {}
    for strategy in ("vector", "hybrid"):
        report = run_strategy(index, strategy, top_k=5, min_score=0.0)
        summary = summarize(report)
        assert set(summary) >= {"hit@1", "hit@5", "mrr@5", "neg_refused", "ranks"}, summary
        results[strategy] = summary

    # 比对逻辑本身也要能跑：同一条基线应当"通过"，动过的基线应当"报问题"
    problems = compare("vector", results["vector"], results["vector"])
    assert problems == [], problems
    broken = dict(results["vector"], **{"hit@1": 0.0})
    assert compare("vector", broken, results["vector"]), "退化没有被拦住，比对逻辑有问题"

    print("selftest 通过：两种策略都能跑，基线比对能拦住退化")
    return 0


# ---------------- 主流程 ----------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="50 条固定回归 + 基线比对")
    parser.add_argument("--strategies", default="vector,hybrid",
                        help="逗号分隔，可选 vector / hybrid")
    parser.add_argument("--with-rerank", action="store_true", help="额外跑 LLM rerank（花钱）")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=None,
                        help="默认用 rag_core.DEFAULT_MIN_SCORE")
    parser.add_argument("--update-baseline", action="store_true", help="把本次结果写成新基线")
    parser.add_argument("--json-out", default="", help="报告输出路径（默认自动带日期）")
    parser.add_argument("--selftest", action="store_true", help="不联网自检")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    import rag_core as rag

    min_score = rag.DEFAULT_MIN_SCORE if args.min_score is None else args.min_score
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]

    started = time.perf_counter()
    index = build_real_index()
    print(f"索引就绪：{len(index.chunks)} 个片段（{rag.EMBED_MODEL}），"
          f"阈值 {min_score}，top_k {args.top_k}\n")

    reports: dict[str, dict] = {}
    for strategy in strategies:
        report = run_strategy(index, strategy, args.top_k, min_score)
        reports[strategy] = report
    if args.with_rerank:
        reports["vector+rerank"] = run_rerank(index, args.top_k, min_score)

    rows = [(name, summarize(report)) for name, report in reports.items()]
    print_table(rows)
    print(f"\n耗时 {time.perf_counter() - started:.1f}s；"
          f"正样本 {len(rows[0][1]['ranks'])} 条，负样本 10 条")

    baseline = None
    if BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    all_problems: list[str] = []
    drift_lines: list[str] = []
    if baseline and not args.update_baseline:
        for name, item in rows:
            base = baseline.get("strategies", {}).get(name)
            all_problems += compare(name, item, base)
            drift_lines += drift(name, item, base or {})
        print("\n— 与基线比对 —")
        if all_problems:
            for line in all_problems:
                print(line)
        else:
            print("通过：没有指标超出容差")
        if drift_lines:
            print("\n— 逐题变化（仅提示，不参与判定）—")
            for line in drift_lines:
                print(line)

    report_path = Path(args.json_out) if args.json_out else (
        REPORT_DIR / f"regression_{time.strftime('%Y%m%d_%H%M')}.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps({"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "params": {"top_k": args.top_k, "min_score": min_score,
                               "embed_model": rag.EMBED_MODEL,
                               "chunk": [rag.CHUNK_SIZE, rag.CHUNK_OVERLAP, rag.PACK_UNTIL]},
                    "strategies": dict(rows),
                    "details": reports},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"报告：{report_path}")

    if args.update_baseline:
        payload = {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "params": {"top_k": args.top_k, "min_score": min_score,
                       "embed_model": rag.EMBED_MODEL,
                       "chunk": [rag.CHUNK_SIZE, rag.CHUNK_OVERLAP, rag.PACK_UNTIL]},
            "strategies": dict(rows),
        }
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BASELINE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
        print(f"基线已更新：{BASELINE_PATH}")
        return 0

    return 1 if all_problems else 0


if __name__ == "__main__":
    sys.exit(main())

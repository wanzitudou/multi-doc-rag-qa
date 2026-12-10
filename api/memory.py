"""多轮记忆：把"那它呢"这类追问改写成可独立检索的问题。

为什么必须改写而不是直接把历史拼进 Prompt：
- 检索是靠**当前 query 的向量**去找片段的，历史对话再多也不影响召回；
  不做改写的话，追问句"那它多久换一次"里的"它"没有任何语义，召回必然偏。
- 改写只花一次很短的大模型调用（几十 token），比把整段历史喂进生成便宜得多。

三条保守策略（都为了"改写不添乱"）：
1. 没有历史 → 不调用大模型，原样返回；
2. 没有 API Key 或调用失败 → 原样返回（宁可答得差点，也不能因为改写把问题搞坏）；
3. 改写结果异常（空、太长、包含换行/解释性文字）→ 原样返回。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

PROMPT = """把用户的最新问题改写成可以独立检索的完整问题。

规则：
- 用历史对话补全代词和省略（"它/这个/那个"指什么），不要改变原意；
- 如果最新问题本身已经完整，原样输出；
- 只输出改写后的问题，不要解释、不要加引号、不要换行。

历史对话：
{history}

最新问题：{question}
"""

RESTRICTED = ("改写", "问题：", "答案：", "输出")

# 指代词/省略词：只有出现这些，才值得花一次大模型调用去补全。
# 实测（2026-12-10）：改写一次要 0.4~1.0 秒，而"电池能用多久"这种自足问题根本不需要改写。
# 现在大多数问题会被直接跳过，只有追问才付费。
REFERENTIAL = (
    "它", "它们", "这个", "那个", "这款", "那款", "这货", "那货",
    "上面", "刚才", "前面", "那", "这", "该", "其",
)
MIN_LEN_DEFAULT = 4      # 只有极短的追问（"多久？""多少钱？"）才需要补全


def needs_rewrite(question: str, history: Sequence[dict]) -> bool:
    """要不要花一次 LLM 调用去改写。

    实测（2026-12-10）：改写是一次 0.4~1.0 秒的大模型调用，不能见问题就改。
    只有下面两种情况才值得：
    1. 句子里有指代词（它 / 这个 / 那款 / 上面…）—— 不看上下文就没法检索；
    2. 极短（≤4 字，如"多久？""多少钱？"）—— 省略了主语。
    其余情况都是自足问题，直接原样检索；这也让"同一个问题问两次"能命中答案缓存
    （否则每次改写结果可能不同，缓存永远不命中）。
    """
    if not history:
        return False
    text = question.strip()
    if not text:
        return False
    if any(word in text for word in REFERENTIAL):
        return True
    return len(text) <= MIN_LEN_DEFAULT

# 指代词/省略词：只有出现这些，才值得花一次大模型调用去补全。
# 实测（2026-12-10）：改写一次要 0.4~1.0 秒，而"电池能用多久"这种自足问题根本不需要改写。
# 现在大多数问题会被直接跳过，只有追问才付费。
REFERENTIAL = (
    "它", "它们", "这个", "那个", "这款", "那款", "这货", "那货",
    "上面", "刚才", "前面", "那", "这", "该", "其",
)
MIN_LEN_DEFAULT = 4      # 只有极短的追问（"多久？""多少钱？"）才需要补全


def needs_rewrite(question: str, history: Sequence[dict]) -> bool:
    """要不要花一次 LLM 调用去改写。

    实测（2026-12-10）：改写是一次 0.4~1.0 秒的大模型调用，不能见问题就改。
    只有下面两种情况才值得：
    1. 句子里有指代词（它 / 这个 / 那款 / 上面…）—— 不看上下文就没法检索；
    2. 极短（≤4 字，如"多久？""多少钱？"）—— 省略了主语。
    其余情况都是自足问题，直接原样检索；这也让"同一个问题问两次"能命中答案缓存
    （否则每次改写结果可能不同，缓存永远不命中）。
    """
    if not history:
        return False
    text = question.strip()
    if not text:
        return False
    if any(word in text for word in REFERENTIAL):
        return True
    return len(text) <= MIN_LEN_DEFAULT


@dataclass(frozen=True)
class RewriteResult:
    question: str          # 用于检索的问题（未改写时等于原问题）
    rewritten: bool
    reason: str = ""


def _format_history(items: Sequence[dict], turns: int) -> str:
    lines: list[str] = []
    for item in list(items)[:turns]:          # registry 按时间倒序返回，取最近 N 轮
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip().replace("\n", " ")
        if question:
            lines.append(f"Q: {question}")
        if answer:
            lines.append(f"A: {answer[:120]}")
    return "\n".join(reversed(lines))


def _clean(raw: str, original: str) -> RewriteResult:
    # 先取第一行再剥引号：模型常输出「“完整问题”\n解释：...」这种格式
    text = (raw or "").strip()
    text = text.splitlines()[0].strip() if text else ""
    text = text.strip('"').strip("“”").strip()
    if not text:
        return RewriteResult(original, False, "空输出")
    if len(text) > 100:
        return RewriteResult(original, False, "输出过长")
    if any(word in text for word in RESTRICTED):
        return RewriteResult(original, False, "输出包含解释性文字")
    if text == original:
        return RewriteResult(original, False, "与原文相同")
    return RewriteResult(text, True, "")


async def rewrite_question(
    question: str,
    history: Sequence[dict],
    api_key: str | None,
    model: str,
    base_url: str,
    turns: int = 2,
    timeout: float = 8.0,
) -> RewriteResult:
    """调用大模型做一次"指代补全"。任何异常都退回原问题。"""
    if not history or not api_key:
        return RewriteResult(question, False, "无历史或无 Key")

    import httpx

    payload = {
        "model": model,
        "messages": [{"role": "user",
                      "content": PROMPT.format(history=_format_history(history, turns),
                                               question=question)}],
        "temperature": 0.0,
        "max_tokens": 80,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{base_url}/chat/completions", headers=headers, json=payload)
        if resp.status_code != 200:
            return RewriteResult(question, False, f"改写失败 {resp.status_code}")
        raw = resp.json()["choices"][0]["message"]["content"]
    except Exception as exc:                       # 网络/格式异常一律退回原问题
        return RewriteResult(question, False, f"改写异常 {type(exc).__name__}")

    return _clean(raw, question)

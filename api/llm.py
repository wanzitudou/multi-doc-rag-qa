"""流式调用大模型（SSE）。

为什么不用 `rag_core.generate`：那个是"一次性返回整段"的实现，网页版要的是逐字出。
但 Prompt 必须完全一致，所以这里复用 `rag_core.build_prompt`，不复制第二份 Prompt 逻辑。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

import rag_core as rag


def _payload(question: str, hits: Sequence[rag.Hit], model: str) -> dict:
    return {
        "model": model,
        "messages": [{"role": "user", "content": rag.build_prompt(question, hits)}],
        "temperature": 0.3,
        "stream": True,
    }


async def stream_answer(
    question: str,
    hits: Sequence[rag.Hit],
    api_key: str | None,
    model: str,
    base_url: str,
) -> AsyncIterator[str]:
    """逐 token 产出回答。异常一律转成可读文本产出，由上层决定怎么呈现。"""
    import httpx

    if not api_key:
        yield "未配置 API Key：请在环境变量里设置 DEEPSEEK_API_KEY。"
        return

    url = f"{base_url}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        async with (
            httpx.AsyncClient(timeout=60) as client,
            client.stream("POST", url, headers=headers,
                          json=_payload(question, hits, model)) as resp,
        ):
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    yield f"API 请求失败（{resp.status_code}）：{body[:200]}"
                    return
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        import json

                        delta = json.loads(data)["choices"][0]["delta"].get("content")
                    except (KeyError, IndexError, ValueError):
                        continue
                    if delta:
                        yield delta
    except Exception as exc:                      # 网络异常不抛给客户端，转成可读文本
        yield f"请求异常：{type(exc).__name__}: {exc}"

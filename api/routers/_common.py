"""路由共用的小工具：取 Runtime、拼 SSE 帧。

放这里是为了避免每个 router 各写一份；它们都只依赖标准库，不碰业务。
"""

from __future__ import annotations

import json

from fastapi import Request

from ..runtime import Runtime


def runtime_of(request: Request) -> Runtime:
    return request.app.state.runtime


def sse_frame(event: str, data: dict) -> str:
    """SSE 一帧：`event: xxx` + `data: {json}` + 空行（客户端按空行切帧）。"""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

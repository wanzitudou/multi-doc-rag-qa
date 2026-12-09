"""对外的请求 / 响应模型。这是唯一需要维护的"接口契约"。

约定：字段名一旦对外发布就不改（客户端会依赖），改语义要加新字段并存。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500, description="用户问题")
    session_id: str | None = Field(default=None, max_length=128, description="会话标识，用于查历史")
    top_k: int = Field(default=5, ge=1, le=10, description="召回片段数")
    strategy: Literal["vector", "hybrid"] | None = Field(
        default=None, description="检索策略；不传则用服务端默认（默认 vector）"
    )


class SourceRef(BaseModel):
    """引用来源：与 Prompt 里的 [1][2] 编号一一对应。"""

    n: int = Field(ge=1, description="引用编号，从 1 开始")
    source: str
    index: int = Field(ge=0, description="片段在文件内的序号")
    score: float
    text: str = Field(description="片段前 120 字，供前端展示")


class UploadResponse(BaseModel):
    doc_id: str
    source: str
    chunks: int
    action: Literal["created", "updated", "unchanged"]
    fingerprint: str


class DeleteResponse(BaseModel):
    source: str
    deleted_chunks: int


class HealthResponse(BaseModel):
    status: str
    chunks: int
    model: str
    collection: str
    version: str


class HistoryItem(BaseModel):
    question: str
    answer: str
    sources: list[SourceRef] = Field(default_factory=list)
    created_at: str
    elapsed_ms: int | None = None


class HistoryResponse(BaseModel):
    session_id: str
    items: list[HistoryItem]

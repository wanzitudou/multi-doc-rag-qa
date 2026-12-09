"""文档路由：上传（含增量判断）、删除、列表。"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile

from ..auth import require_api_key
from ..ingest import delete_document, ingest_file, safe_filename
from ..schemas import DeleteResponse, UploadResponse
from ._common import runtime_of

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("/upload", response_model=UploadResponse)
async def upload(request: Request, file: UploadFile) -> UploadResponse:
    """上传一份文档。

    - 同内容重复上传 → `action=unchanged`，**不重新编码**（增量省的就是这个时间）
    - 内容变了 → 先按文件名删旧片段再写新的，片段数不会重复累加
    """
    rt = runtime_of(request)
    filename = safe_filename(file.filename or "upload.txt")
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix not in rt.settings.allowed_suffixes:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型：{suffix or '(无扩展名)'}；"
                   f"允许 {', '.join(rt.settings.allowed_suffixes)}",
        )

    raw = await file.read()
    if len(raw) > rt.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413,
                            detail=f"文件超过 {rt.settings.max_upload_mb} MB 上限")
    if not raw:
        raise HTTPException(status_code=400, detail="文件是空的")

    target = rt.settings.upload_dir / filename
    target.write_bytes(raw)

    try:
        # 解析 + 切块 + 编码都在线程池里跑：一份 PDF 编码上百个片段要几秒，
        # 放在事件循环里会让其它请求（包括 /health）一起卡住。
        result = await asyncio.to_thread(
            ingest_file, target, rt.store, rt.registry, rt.encoder
        )
    except ValueError as exc:                 # 解析失败 / 扫描件 / 无有效文本
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if result["action"] != "unchanged":
        rt.reload_index()                     # 只有真的写入了才重读内存索引
    return UploadResponse(**result)


@router.delete("/documents/{source}", response_model=DeleteResponse)
async def remove_document(source: str, request: Request) -> DeleteResponse:
    rt = runtime_of(request)
    deleted = delete_document(source, rt.store, rt.registry)
    if deleted:
        rt.reload_index()
    return DeleteResponse(source=source, deleted_chunks=deleted)


@router.get("/documents")
async def list_documents(request: Request) -> dict:
    rt = runtime_of(request)
    return {
        "chunks": rt.chunks,
        "documents": [
            {"doc_id": d.doc_id, "source": d.source, "chunks": d.chunks,
             "fingerprint": d.fingerprint, "updated_at": d.updated_at}
            for d in rt.registry.documents()
        ],
    }

"""文档解析 + 切块 + 编码 + 落盘，以及"只重建变了的文档"这条增量逻辑。

增量更新的三个键（这三层要分清，否则会答不上"你怎么知道该删哪些片段"）：
- **文件指纹**：内容哈希（`sha1(内容)[:12]`）—— 决定"要不要干活"
- **文档登记表**（api/registry.py）：`source → doc_id / 指纹 / 片段数` —— 决定"删哪些旧片段"
- **片段 id**：`{source}#{index}` —— 保证还能溯源到"第几段"

为什么用**内容哈希**而不是"大小 + mtime"：上传是把字节写到 `data/uploads/` 再入库的，
每写一次 mtime 都会变，用 mtime 做指纹会把"同内容重复上传"误判成"更新"，增量就失去意义。
Streamlit 那边用"大小 + mtime"是为了每次刷新页面都少读一遍文档（快路径）；
接口这边用内容哈希，是为了判得准（正确路径）。两者目的不同，不必统一。
"""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Callable, Protocol

import rag_core as rag

from .registry import DocumentRecord, Registry, now_iso
from .storage import VectorStore


class Encoder(Protocol):
    """只要求有 encode(texts, normalize_embeddings=...)：真模型和测试替身都满足。"""

    def encode(self, texts, normalize_embeddings: bool = ..., show_progress_bar: bool = ...): ...


def file_fingerprint(path: str | Path) -> str:
    """内容指纹：同一份内容永远同一个值，和写入时间、路径都无关。"""
    data = Path(path).read_bytes()
    return hashlib.sha1(data).hexdigest()[:12]


def read_document(path: str | Path) -> str:
    """按扩展名读成纯文本。PDF 用 pypdf，扫描件（无文本层）显式报错，不静默入库。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md", ".markdown"):
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
        if not text.strip():
            raise ValueError("这个 PDF 没有文本层（可能是扫描件），需要先做 OCR 再上传")
        return text
    raise ValueError(f"不支持的文件类型：{suffix}（目前支持 .txt / .md / .pdf）")


def ingest_file(
    path: str | Path,
    store: VectorStore,
    registry: Registry,
    encoder: Encoder,
    chunk_size: int = rag.CHUNK_SIZE,
    overlap: int = rag.CHUNK_OVERLAP,
    pack_until: int = rag.PACK_UNTIL,
) -> dict:
    """把一份文档写进向量库。返回 {doc_id, source, chunks, action, fingerprint}。

    action:
    - created：登记表里没有
    - unchanged：指纹一样 → 直接返回，**不做任何编码**（这正是增量省下来的时间）
    - updated：指纹变了 → 先按 source 删旧片段，再写新片段
    """
    path = Path(path)
    source = path.name
    fingerprint = file_fingerprint(path)
    # 切块参数也是"入库输入"的一部分：改了 CHUNK_SIZE 却不重切，索引内容就和配置不符了。
    # 这条是属性/不变量排查里发现的真反例（见 docs/不变量清单-2026-12-10.md 的 I17）。
    params = f"{chunk_size}/{overlap}/{pack_until}"
    record = registry.get_document(source)

    if record and record.fingerprint == fingerprint and record.chunk_params == params:
        return {
            "doc_id": record.doc_id,
            "source": source,
            "chunks": record.chunks,
            "action": "unchanged",
            "fingerprint": fingerprint,
            "chunk_params": params,
        }

    text = read_document(path)
    pieces = rag.split_text(text, size=chunk_size, overlap=overlap, pack_until=pack_until)
    chunks = [rag.Chunk(text=piece, source=source, index=i) for i, piece in enumerate(pieces)]
    if not chunks:
        raise ValueError("解析后没有可用文本（可能只有页眉页脚或过短），未入库")

    embeddings = encoder.encode(
        [c.text for c in chunks], normalize_embeddings=True, show_progress_bar=False
    )

    if record:
        store.delete_source(source)      # 先删旧片段：文件变短时不会留下残余
        doc_id, action = record.doc_id, "updated"
    else:
        doc_id, action = uuid.uuid4().hex[:12], "created"

    written = store.upsert(chunks, embeddings, fingerprint=fingerprint, doc_id=doc_id)
    try:
        registry.save_document(
            DocumentRecord(
                doc_id=doc_id, source=source, fingerprint=fingerprint,
                chunk_params=params, chunks=written, updated_at=now_iso(),
            )
        )
    except Exception:
        # 登记表写失败就把刚写进去的片段回滚，避免"向量库里有一份、登记表里没有"的孤儿（I9）。
        # 更新场景下旧片段已被删掉，这次回滚会让这篇文档暂时缺失——这是没有跨库事务的代价，
        # 但至少不会留下永远清不掉、也算不进统计的孤儿片段。
        store.delete_source(source)
        raise
    return {"doc_id": doc_id, "source": source, "chunks": written,
            "action": action, "fingerprint": fingerprint, "chunk_params": params}


def delete_document(source: str, store: VectorStore, registry: Registry) -> int:
    deleted = store.delete_source(source)
    registry.delete_document(source)
    return deleted


def safe_filename(name: str) -> str:
    """只保留文件名本身，去掉路径与可疑字符（防路径穿越，也避免中文名被系统拒绝）。"""
    name = Path(name).name
    name = re.sub(r"[\\/:*?\"<>|]", "_", name).strip()
    return name or "upload.txt"


def bootstrap_knowledge_dir(
    knowledge_dir: str | Path, store: VectorStore, registry: Registry, encoder: Encoder
) -> list[dict]:
    """把 knowledge_base/ 里已有的文档同步进向量库（只处理有变化的）。"""
    folder = Path(knowledge_dir)
    results: list[dict] = []
    if not folder.is_dir():
        return results
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in (".txt", ".md", ".markdown", ".pdf"):
            try:
                results.append(ingest_file(path, store, registry, encoder))
            except ValueError as exc:      # 单个文件坏掉不该让整批失败
                results.append({"source": path.name, "action": "skipped", "error": str(exc)})
    return results

"""向量库适配层：Chroma 的唯一入口。

设计要点（面试常问的三个点，都写在这里）：
1. **只在这里出现 chromadb**：将来换 FAISS 只改这个文件，`ingest.py`、路由层不动。
2. **距离不是相似度**：collection 用 `hnsw:space=cosine` 时，`query` 返回的是
   `距离 = 1 - 余弦相似度`。我们对外一律换成相似度（`1 - distance`），
   否则 0.40 这个阈值的方向就反了。
3. **落盘位置**：`PersistentClient(path=...)`，重启后数据还在；collection 名必须
   ≥3 个字符（Chroma 的校验规则，`"kb"` 会直接抛 InvalidArgumentError）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

import rag_core as rag

COLLECTION_METADATA = {"hnsw:space": "cosine"}


class VectorStore:
    def __init__(self, path: str | Path, collection: str = "kb_main") -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        if len(collection) < 3:
            raise ValueError("Chroma 要求 collection 名至少 3 个字符")

        Path(path).mkdir(parents=True, exist_ok=True)
        # anonymized_telemetry=False：CI / 内网环境不要往外发遥测，避免无谓的失败与延迟
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = collection
        self._col = self._client.get_or_create_collection(
            name=collection, metadata=COLLECTION_METADATA
        )

    # ---------------- 写 ----------------
    def upsert(
        self,
        chunks: Sequence[rag.Chunk],
        embeddings: np.ndarray,
        fingerprint: str,
        doc_id: str,
    ) -> int:
        """片段 id 固定为 `{source}#{index}`：同一份文件重新入库时是覆盖，不会重复累加。"""
        if not chunks:
            return 0
        ids = [f"{c.source}#{c.index}" for c in chunks]
        metadatas = [
            {"source": c.source, "index": c.index, "doc_id": doc_id, "fingerprint": fingerprint}
            for c in chunks
        ]
        self._col.upsert(
            ids=ids,
            embeddings=np.asarray(embeddings, dtype=float).tolist(),
            documents=[c.text for c in chunks],
            metadatas=metadatas,
        )
        return len(ids)

    def delete_source(self, source: str) -> int:
        """按文件名删掉它的全部片段。返回删了多少个（用于接口回显）。"""
        existing = self._col.get(where={"source": source}, include=[])
        ids = existing.get("ids") or []
        if ids:
            self._col.delete(ids=ids)
        return len(ids)

    # ---------------- 读 ----------------
    def count(self) -> int:
        return int(self._col.count())

    def load_index(self, model) -> rag.Index:
        """把落盘的片段读回成 `rag_core.Index`，让检索逻辑保持"纯 numpy 余弦"不变。"""
        data = self._col.get(include=["embeddings", "documents", "metadatas"])
        ids = data.get("ids") or []
        if not ids:
            return rag.Index(model=model, chunks=[], embeddings=np.zeros((0, 1), dtype=np.float32))

        embeddings = data.get("embeddings")
        matrix = np.asarray(embeddings, dtype=np.float32)
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []

        chunks = [
            rag.Chunk(
                text=doc or "",
                source=(meta or {}).get("source", "unknown"),
                index=int((meta or {}).get("index", 0)),
            )
            for doc, meta in zip(documents, metadatas)
        ]
        return rag.Index(model=model, chunks=chunks, embeddings=matrix)

    def sources(self) -> list[str]:
        data = self._col.get(include=["metadatas"])
        return sorted({(m or {}).get("source", "") for m in (data.get("metadatas") or [])} - {""})

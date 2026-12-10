"""SQLite 里的两张表：文档登记表 + 问答历史。

为什么要"文档登记表"：增量更新需要知道"这份文件上次是什么指纹、切出了哪些片段"，
只靠向量库做不到"按文件删除旧片段"这件事的语义（Chroma 只能按 id 或 metadata 删，
但"该删哪些 id"这种映射关系得自己存）。

为什么不直接把它塞进 Chroma 的 metadata：Chroma 的 metadata 是检索用的附属信息，
把业务记录混进去，将来换向量库就得重建一次；单独一张表反而更稳。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id      TEXT PRIMARY KEY,
    source      TEXT UNIQUE NOT NULL,
    fingerprint TEXT NOT NULL,
    chunk_params TEXT NOT NULL DEFAULT '',   -- 切块参数；变了必须重切（见 I17）
    chunks      INTEGER NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    question   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    sources    TEXT NOT NULL,
    elapsed_ms INTEGER,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_history_session ON history(session_id, id DESC);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    source: str
    fingerprint: str
    chunks: int
    updated_at: str
    chunk_params: str = ""


class Registry:
    """薄薄一层 SQLite 封装：每次调用新建连接，避免多线程共享连接的老问题。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            self._migrate(conn)

    def _migrate(self, conn) -> None:
        """老库补列：chunk_params 是 2026-12-10 加的，旧行留空串 → 下次入库会自动重算一次。"""
        cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
        if "chunk_params" not in cols:
            conn.execute("ALTER TABLE documents ADD COLUMN chunk_params TEXT NOT NULL DEFAULT ''")
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ---------------- 文档登记 ----------------
    def get_document(self, source: str) -> DocumentRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE source = ?", (source,)).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def save_document(self, record: DocumentRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (doc_id, source, fingerprint, chunk_params, chunks, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    fingerprint = excluded.fingerprint,
                    chunk_params = excluded.chunk_params,
                    chunks      = excluded.chunks,
                    updated_at  = excluded.updated_at
                """,
                (record.doc_id, record.source, record.fingerprint,
                 record.chunk_params, record.chunks, record.updated_at),
            )

    def delete_document(self, source: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE source = ?", (source,))

    def documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY source").fetchall()
        return [DocumentRecord(**dict(r)) for r in rows]

    # ---------------- 问答历史 ----------------
    def add_history(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: list[dict],
        elapsed_ms: int | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO history (session_id, question, answer, sources, elapsed_ms, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, question, answer, json.dumps(sources, ensure_ascii=False),
                 elapsed_ms, now_iso()),
            )

    def history(self, session_id: str, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT question, answer, sources, elapsed_ms, created_at FROM history"
                " WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        out = []
        for row in rows:
            item = dict(row)
            item["sources"] = json.loads(item["sources"] or "[]")
            out.append(item)
        return out

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

import numpy as np


class VectorStore:

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS sources (
                    source TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_model TEXT NOT NULL
                )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_model ON chunks(embedding_model)")

    def add_source(self, source: str, kind: str = "document") -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sources(source, kind, updated_at) VALUES(?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(source) DO UPDATE SET kind=excluded.kind, updated_at=CURRENT_TIMESTAMP",
                (source, kind),
            )

    def list_sources(self, kind: str | None = None) -> list[dict[str, str]]:
        with self._connect() as conn:
            if kind:
                rows = conn.execute(
                    "SELECT source, kind FROM sources WHERE kind=? ORDER BY source", (kind,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT source, kind FROM sources ORDER BY kind, source").fetchall()
        return [dict(row) for row in rows]

    def remove_source(self, source: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE source=?", (source,))
            conn.execute("DELETE FROM sources WHERE source=?", (source,))

    def replace_source(
        self,
        source: str,
        kind: str,
        items: Iterable[dict[str, Any]],
        vectors: Iterable[Iterable[float]],
        embedding_model: str,
    ) -> int:
        items_list = list(items)
        vectors_list = list(vectors)
        if len(items_list) != len(vectors_list):
            raise ValueError("The number of text chunks and embeddings does not match.")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO sources(source, kind, updated_at) VALUES(?, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(source) DO UPDATE SET kind=excluded.kind, updated_at=CURRENT_TIMESTAMP",
                (source, kind),
            )
            conn.execute("DELETE FROM chunks WHERE source=?", (source,))
            rows = []
            for item, vector in zip(items_list, vectors_list):
                array = np.asarray(vector, dtype=np.float32)
                rows.append(
                    (
                        source,
                        kind,
                        str(item["text"]),
                        json.dumps(item.get("metadata", {}), ensure_ascii=False),
                        array.tobytes(),
                        embedding_model,
                    )
                )
            conn.executemany(
                "INSERT INTO chunks(source, kind, text, metadata, embedding, embedding_model) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                rows,
            )
        return len(rows)

    def search(
        self,
        query_vector: Iterable[float],
        embedding_model: str,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        query = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(query))
        if q_norm == 0:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, source, kind, text, metadata, embedding FROM chunks "
                "WHERE embedding_model=?",
                (embedding_model,),
            ).fetchall()

        matches: list[dict[str, Any]] = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32)
            if vector.size != query.size:
                continue
            denom = q_norm * float(np.linalg.norm(vector))
            score = float(np.dot(query, vector) / denom) if denom else 0.0
            matches.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "kind": row["kind"],
                    "text": row["text"],
                    "metadata": json.loads(row["metadata"]),
                    "score": score,
                }
            )
        matches.sort(key=lambda item: item["score"], reverse=True)
        return matches[: max(1, limit)]

    def count_chunks(self, kind: str | None = None) -> int:
        with self._connect() as conn:
            if kind:
                row = conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE kind=?", (kind,)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()
        return int(row["n"])

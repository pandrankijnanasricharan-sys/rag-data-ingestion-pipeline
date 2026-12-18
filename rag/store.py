"""Persistent SQLite + FAISS vector store.

SQLite is the source of truth. The FAISS index is a rebuildable search cache,
so a failed index write never leaves the only copy of an embedding unavailable.
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePath
from typing import Optional

import faiss
import numpy as np


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str


class VectorStore:
    def __init__(self, index_dir: Path, dim: int):
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError("Embedding dimension must be a positive integer.")
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.index_path = self.dir / "faiss.index"
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(
            self.dir / "chunks.db", check_same_thread=False, timeout=30.0
        )
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout = 30000")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self._init_db()
        self.index = self._load_or_rebuild()

    @staticmethod
    def validate_document_name(name: str) -> str:
        """Accept a display filename, never a path or control-character payload."""
        if not isinstance(name, str):
            raise ValueError("Document name must be text.")
        clean = name.strip()
        if (not clean or clean in {".", ".."} or PurePath(clean).name != clean
                or "/" in clean or "\\" in clean
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in clean)):
            raise ValueError("Invalid document name. Use a plain filename without path components.")
        if len(clean) > 255:
            raise ValueError("Document name must be 255 characters or fewer.")
        return clean

    def _init_db(self) -> None:
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS documents(
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    sha256 TEXT NOT NULL,
                    n_chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_idx INTEGER NOT NULL,
                    page INTEGER,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_doc_chunk ON chunks(doc_id, chunk_idx);
                """
            )
            row = self.conn.execute("SELECT value FROM meta WHERE key='dim'").fetchone()
            if row is None:
                self.conn.execute("INSERT INTO meta VALUES('dim', ?)", (str(self.dim),))
                self.conn.commit()
            elif int(row["value"]) != self.dim:
                raise ValueError(
                    f"Existing index was built with EMBED_DIM={row['value']} but the current setting is "
                    f"{self.dim}. Set EMBED_DIM={row['value']} or delete the '{self.dir}' folder and re-ingest."
                )

    def _new_index(self) -> faiss.Index:
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def _database_ids(self) -> np.ndarray:
        rows = self.conn.execute("SELECT id FROM chunks ORDER BY id").fetchall()
        return np.asarray([r[0] for r in rows], dtype=np.int64)

    def _load_or_rebuild(self) -> faiss.Index:
        if self.index_path.exists():
            try:
                idx = faiss.read_index(str(self.index_path))
                expected = self._database_ids()
                actual = faiss.vector_to_array(idx.id_map) if hasattr(idx, "id_map") else np.array([])
                if (idx.d == self.dim and idx.ntotal == len(expected)
                        and np.array_equal(np.sort(actual), expected)):
                    return idx
            except Exception:
                # SQLite contains the original embeddings; a bad cache is recoverable.
                pass
        return self.rebuild_index()

    def rebuild_index(self) -> faiss.Index:
        with self.lock:
            idx = self._new_index()
            rows = self.conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
            if rows:
                ids = np.asarray([r["id"] for r in rows], dtype=np.int64)
                expected_bytes = self.dim * np.dtype(np.float32).itemsize
                vectors = []
                for row in rows:
                    blob = row["embedding"]
                    if len(blob) != expected_bytes:
                        raise ValueError(f"Corrupt embedding for chunk {row['id']}: expected {expected_bytes} bytes.")
                    vectors.append(np.frombuffer(blob, dtype=np.float32))
                vecs = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
                if not np.isfinite(vecs).all():
                    raise ValueError("Stored embeddings contain non-finite values; rebuild the affected documents.")
                idx.add_with_ids(vecs, ids)
            # Update the in-memory cache before disk I/O; if persistence fails,
            # current-process searches still reflect the committed SQLite state.
            self.index = idx
            self._write_index(idx)
            return idx

    def _write_index(self, index: faiss.Index) -> None:
        tmp = self.index_path.with_name(self.index_path.name + ".tmp")
        try:
            faiss.write_index(index, str(tmp))
            os.replace(tmp, self.index_path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def _save(self) -> None:
        self._write_index(self.index)

    def reload(self) -> None:
        """Re-sync from disk, e.g. after ingestion in another process."""
        with self.lock:
            self.index = self._load_or_rebuild()

    def add_document(self, name: str, sha256: str, pieces: list[dict], embeddings: np.ndarray) -> int:
        name = self.validate_document_name(name)
        if len(pieces) != len(embeddings):
            raise ValueError("The number of chunks must match the number of embeddings.")
        if not pieces:
            raise ValueError("Cannot store a document without chunks.")
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.shape != (len(pieces), self.dim):
            raise ValueError(f"Embeddings must have shape ({len(pieces)}, {self.dim}).")
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain only finite numbers.")
        vectors = np.ascontiguousarray(vectors)
        if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256 or ""):
            raise ValueError("sha256 must be a 64-character hexadecimal digest.")
        for i, piece in enumerate(pieces):
            if not isinstance(piece.get("text"), str) or not piece["text"].strip():
                raise ValueError(f"Chunk {i} must contain non-empty text.")
            if "chunk_idx" not in piece:
                raise ValueError(f"Chunk {i} is missing chunk_idx.")

        # Commit SQLite first. If the FAISS cache write fails, it can be rebuilt
        # from committed embeddings on the next open/reload.
        with self.lock:
            try:
                with self.conn:
                    self.conn.execute("DELETE FROM documents WHERE name=?", (name,))
                    cur = self.conn.execute(
                        "INSERT INTO documents(name, sha256, n_chunks, created_at) VALUES(?,?,?,?)",
                        (name, sha256.lower(), len(pieces), datetime.now(timezone.utc).isoformat(timespec="seconds")),
                    )
                    doc_id = cur.lastrowid
                    self.conn.executemany(
                        "INSERT INTO chunks(doc_id, chunk_idx, page, text, embedding) VALUES(?,?,?,?,?)",
                        [(doc_id, p["chunk_idx"], p.get("page"), p["text"], emb.tobytes())
                         for p, emb in zip(pieces, vectors)],
                    )
            except sqlite3.Error:
                self.conn.rollback()
                raise
            self.rebuild_index()
            return int(doc_id)

    def delete_document(self, name: str) -> bool:
        name = self.validate_document_name(name)
        with self.lock:
            try:
                with self.conn:
                    cur = self.conn.execute("DELETE FROM documents WHERE name=?", (name,))
                    deleted = cur.rowcount > 0
            except sqlite3.Error:
                self.conn.rollback()
                raise
            if deleted:
                self.rebuild_index()
            return deleted

    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        if not isinstance(k, int) or k <= 0:
            raise ValueError("Search k must be a positive integer.")
        q = np.asarray(qvec, dtype=np.float32)
        if q.size != self.dim or not np.isfinite(q).all():
            raise ValueError(f"Query embedding must contain {self.dim} finite values.")
        q = np.ascontiguousarray(q.reshape(1, self.dim))
        with self.lock:
            if self.index.ntotal == 0:
                return []
            scores, ids = self.index.search(q, min(k, self.index.ntotal))
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        unique_ids = list(dict.fromkeys(int(i) for i in ids))
        found: dict[int, Chunk] = {}
        # Stay below SQLite's common 999 bind-variable limit.
        with self.lock:
            for start in range(0, len(unique_ids), 900):
                batch = unique_ids[start:start + 900]
                placeholders = ",".join("?" for _ in batch)
                rows = self.conn.execute(
                    f"""SELECT c.id, c.doc_id, d.name, c.chunk_idx, c.page, c.text
                        FROM chunks c JOIN documents d ON d.doc_id=c.doc_id
                        WHERE c.id IN ({placeholders})""", batch,
                ).fetchall()
                found.update({r["id"]: Chunk(r["id"], r["doc_id"], r["name"], r["chunk_idx"], r["page"], r["text"]) for r in rows})
        return found

    def all_texts(self) -> list[tuple[int, str]]:
        with self.lock:
            return [(r["id"], r["text"]) for r in self.conn.execute("SELECT id, text FROM chunks ORDER BY id")]

    def signature(self) -> tuple[int, int]:
        with self.lock:
            row = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
            return int(row[0]), int(row[1])

    def get_document(self, name: str) -> Optional[dict]:
        name = self.validate_document_name(name)
        with self.lock:
            row = self.conn.execute("SELECT * FROM documents WHERE name=?", (name,)).fetchone()
            return dict(row) if row else None

    def list_documents(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM documents ORDER BY created_at DESC")]

    def stats(self) -> dict:
        with self.lock:
            docs = int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            return {"documents": docs, "chunks": self._count(), "vectors": int(self.index.ntotal), "dim": self.dim}

    def close(self) -> None:
        with self.lock:
            self.conn.close()

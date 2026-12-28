from __future__ import annotations

import hashlib
import math
import os
import sqlite3
from pathlib import Path

from .config import DATABASE, MAX_DOCUMENT_BYTES, ensure_directories
from .schemas import KnowledgeHit
from .text import short_excerpt, tokens

SUPPORTED = {
    ".txt", ".md", ".rst", ".py", ".java", ".kt", ".js", ".ts", ".html",
    ".css", ".xml", ".json", ".csv", ".toml", ".yaml", ".yml", ".sql",
}
IGNORED_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", "build", "dist", "target", ".idea", ".gradle",
}
SECRET_MARKERS = ("secret", "password", "credential", "id_rsa", ".env", "token")


class KnowledgeStore:
    def __init__(self, database: Path = DATABASE):
        ensure_directories()
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY,
                    source TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    checksum TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_title ON documents(title)")

    def add_document(self, title: str, body: str, source: str, tags: str = "") -> bool:
        body = body.strip()
        if not body:
            return False
        checksum = hashlib.sha256(body.encode("utf-8", "replace")).hexdigest()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT checksum FROM documents WHERE source = ?", (source,)
            ).fetchone()
            if existing and existing["checksum"] == checksum:
                return False
            conn.execute("""
                INSERT INTO documents(source, title, body, tags, checksum, updated_at)
                VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(source) DO UPDATE SET
                    title=excluded.title, body=excluded.body, tags=excluded.tags,
                    checksum=excluded.checksum, updated_at=CURRENT_TIMESTAMP
            """, (source, title, body, tags, checksum))
        return True

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def search(self, query: str, limit: int = 6) -> list[KnowledgeHit]:
        query_terms = list(dict.fromkeys(tokens(query)))
        if not query_terms:
            return []
        with self._connect() as conn:
            rows = conn.execute("SELECT title, source, body, tags FROM documents").fetchall()
        if not rows:
            return []
        document_tokens = [tokens(row["title"] + " " + row["tags"] + " " + row["body"]) for row in rows]
        document_frequency = {
            term: sum(1 for document in document_tokens if term in set(document))
            for term in query_terms
        }
        hits: list[KnowledgeHit] = []
        total = len(rows)
        for row, words in zip(rows, document_tokens):
            counts: dict[str, int] = {}
            for word in words:
                counts[word] = counts.get(word, 0) + 1
            score = 0.0
            title_words = set(tokens(row["title"]))
            tag_words = set(tokens(row["tags"]))
            for term in query_terms:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                df = document_frequency[term]
                idf = math.log(1.0 + (total - df + 0.5) / (df + 0.5))
                score += idf * (tf * 2.2) / (tf + 1.2)
                if term in title_words:
                    score += 1.8
                if term in tag_words:
                    score += 1.0
            if score > 0:
                hits.append(KnowledgeHit(
                    title=row["title"], source=row["source"],
                    excerpt=short_excerpt(row["body"]), score=round(score, 4)
                ))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:max(1, min(limit, 20))]

    def ingest_directory(self, directory: Path, max_files: int = 5000) -> dict[str, int]:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        indexed = skipped = errors = visited = 0
        for current, dirs, names in os.walk(root):
            dirs[:] = [name for name in dirs if name not in IGNORED_DIRS]
            for name in names:
                if visited >= max_files:
                    return {"indexed": indexed, "skipped": skipped, "errors": errors}
                visited += 1
                path = Path(current) / name
                lowered = name.casefold()
                if path.suffix.casefold() not in SUPPORTED or any(m in lowered for m in SECRET_MARKERS):
                    skipped += 1
                    continue
                try:
                    if path.stat().st_size > MAX_DOCUMENT_BYTES:
                        skipped += 1
                        continue
                    body = path.read_text(encoding="utf-8", errors="replace")
                    if not body.strip():
                        skipped += 1
                        continue
                    source = str(path.resolve())
                    if self.add_document(path.name, body, source, path.suffix.lstrip(".")):
                        indexed += 1
                    else:
                        skipped += 1
                except OSError:
                    errors += 1
        return {"indexed": indexed, "skipped": skipped, "errors": errors}

    def list_sources(self, limit: int = 100) -> list[tuple[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT title, source FROM documents ORDER BY title LIMIT ?", (limit,)
            ).fetchall()
        return [(row["title"], row["source"]) for row in rows]

from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import DATABASE, ensure_directories


class ConversationMemory:
    """Mémoire locale SQLite, isolée par identifiant de conversation."""

    def __init__(self, database: Path = DATABASE):
        ensure_directories()
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.database) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id)
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(conversation_id, fact)
                )
            """)

    def add(self, conversation_id: str, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("Rôle de mémoire invalide")
        with sqlite3.connect(self.database) as conn:
            conn.execute(
                "INSERT INTO messages(conversation_id, role, content) VALUES (?, ?, ?)",
                (conversation_id[:100], role, content[:12000]),
            )

    def recent(self, conversation_id: str, limit: int = 8) -> list[tuple[str, str]]:
        with sqlite3.connect(self.database) as conn:
            rows = conn.execute("""
                SELECT role, content FROM messages
                WHERE conversation_id = ? ORDER BY id DESC LIMIT ?
            """, (conversation_id[:100], max(1, min(limit, 30)))).fetchall()
        return list(reversed(rows))

    def remember_fact(self, conversation_id: str, fact: str) -> None:
        fact = fact.strip()[:1000]
        if not fact:
            return
        with sqlite3.connect(self.database) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO facts(conversation_id, fact) VALUES (?, ?)",
                (conversation_id[:100], fact),
            )

    def facts(self, conversation_id: str, limit: int = 20) -> list[str]:
        with sqlite3.connect(self.database) as conn:
            rows = conn.execute("""
                SELECT fact FROM facts WHERE conversation_id = ?
                ORDER BY id DESC LIMIT ?
            """, (conversation_id[:100], max(1, min(limit, 100)))).fetchall()
        return [row[0] for row in rows]

    def forget(self, conversation_id: str) -> None:
        with sqlite3.connect(self.database) as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM facts WHERE conversation_id = ?", (conversation_id,))

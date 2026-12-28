
"""
Pal - Local Memory Store

A lightweight SQLite memory system for a conversational companion.

Only explicitly supplied memories are stored.
The AI layer is responsible for deciding what should be remembered.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_DB = Path(__file__).with_name("pal_memory.sqlite3")


class MemoryStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB) -> None:
        self.db_path = str(db_path)

        with self._connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'shared by user',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

            db.execute("""
                CREATE INDEX IF NOT EXISTS idx_memory_created
                ON memories(created_at DESC)
            """)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(
            self.db_path,
            timeout=10
        )
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _validate_text(text: str, field: str = "Memory") -> str:
        if not isinstance(text, str):
            raise TypeError(f"{field} must be a string.")

        text = text.strip()

        if not text:
            raise ValueError(f"{field} cannot be empty.")

        return text

    @staticmethod
    def _serialize(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    def remember(
        self,
        text: str,
        source: str = "shared by user"
    ) -> int:
        """Save a new memory and return its ID."""

        text = self._validate_text(text)
        source = self._validate_text(source, "Source")
        timestamp = self._timestamp()

        with self._connect() as db:

            # Prevent exact duplicate memories.
            existing = db.execute(
                """
                SELECT id FROM memories
                WHERE text = ? COLLATE NOCASE
                """,
                (text,)
            ).fetchone()

            if existing:
                return int(existing["id"])

            cursor = db.execute(
                """
                INSERT INTO memories
                (text, source, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (text, source, timestamp, timestamp)
            )

            return int(cursor.lastrowid)

    def all(
        self,
        limit: int = 100,
        offset: int = 0
    ) -> list[dict[str, Any]]:
        """Return memories, newest first, with pagination."""

        if limit < 1 or offset < 0:
            raise ValueError("Invalid pagination values.")

        with self._connect() as db:
            rows = db.execute(
                """
                SELECT id, text, source, created_at, updated_at
                FROM memories
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset)
            ).fetchall()

        return [self._serialize(row) for row in rows]

    def search(
        self,
        query: str,
        limit: int = 50
    ) -> list[dict[str, Any]]:
        """Search memories by word or phrase."""

        query = self._validate_text(query, "Search query")

        if limit < 1:
            raise ValueError("Limit must be positive.")

        with self._connect() as db:
            rows = db.execute(
                """
                SELECT id, text, source, created_at, updated_at
                FROM memories
                WHERE instr(LOWER(text), LOWER(?)) > 0
                ORDER BY id DESC
                LIMIT ?
                """,
                (query, limit)
            ).fetchall()

        return [self._serialize(row) for row in rows]

    def forget(self, memory_id: int) -> bool:
        """Delete a memory by ID."""

        with self._connect() as db:
            cursor = db.execute(
                "DELETE FROM memories WHERE id = ?",
                (memory_id,)
            )

        return cursor.rowcount > 0

    def correct(
        self,
        memory_id: int,
        text: str
    ) -> bool:
        """Update a memory and its modification timestamp."""

        text = self._validate_text(text)
        timestamp = self._timestamp()

        with self._connect() as db:
            cursor = db.execute(
                """
                UPDATE memories
                SET text = ?, updated_at = ?
                WHERE id = ?
                """,
                (text, timestamp, memory_id)
            )

        return cursor.rowcount > 0

    def count(self) -> int:
        """Return total number of stored memories."""

        with self._connect() as db:
            result = db.execute(
                "SELECT COUNT(*) AS total FROM memories"
            ).fetchone()

        return int(result["total"])


def run_cli() -> None:
    store = MemoryStore()

    print("\nPal Memory Store")
    print("----------------")
    print("Commands: add, list, find, correct, forget, count, quit")

    while True:
        command = input("\nPal > ").strip().lower()

        try:
            if command in {"quit", "exit"}:
                print("Goodbye!")
                break

            elif command == "add":
                detail = input("Memory: ")
                source = input("Source [shared by user]: ").strip()
                memory_id = store.remember(
                    detail,
                    source or "shared by user"
                )
                print(f"Memory saved or already exists. ID: {memory_id}")

            elif command == "list":
                memories = store.all()

                if not memories:
                    print("No memories found.")
                    continue

                for item in memories:
                    print(
                        f"\n#{item['id']} - {item['text']}"
                        f"\nSource: {item['source']}"
                        f"\nCreated: {item['created_at']}"
                    )

            elif command == "find":
                query = input("Search: ")
                results = store.search(query)

                if not results:
                    print("No matching memories.")
                    continue

                for item in results:
                    print(f"#{item['id']} - {item['text']}")

            elif command == "correct":
                memory_id = int(input("Memory ID: "))
                replacement = input("New memory: ")

                if store.correct(memory_id, replacement):
                    print("Memory updated.")
                else:
                    print("Memory not found.")

            elif command == "forget":
                memory_id = int(input("Memory ID: "))

                confirm = input(
                    f"Delete memory #{memory_id}? (yes/no): "
                ).strip().lower()

                if confirm == "yes":
                    print(
                        "Memory deleted."
                        if store.forget(memory_id)
                        else "Memory not found."
                    )
                else:
                    print("Deletion cancelled.")

            elif command == "count":
                print(f"Total memories: {store.count()}")

            else:
                print("Unknown command. Try add, list, find, correct, forget, count or quit.")

        except (ValueError, TypeError) as error:
            print(f"Error: {error}")

        except sqlite3.Error as error:
            print(f"Database error: {error}")


if __name__ == "__main__":
    run_cli()

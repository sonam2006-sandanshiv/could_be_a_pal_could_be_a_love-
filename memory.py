"""Small local memory store for a conversational companion.

This module stores only memories explicitly supplied by the user. An AI layer
can later decide whether a shared detail is worth remembering and pass it here.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DB = Path(__file__).with_name("pal_memory.sqlite3")


class MemoryStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB) -> None:
        self.db_path = str(db_path)
        with self._connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def remember(self, text: str, source: str = "shared by user") -> int:
        """Save a detail the user shared and return its ID."""
        text = text.strip()
        if not text:
            raise ValueError("A memory cannot be empty.")
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO memories (text, source, created_at) VALUES (?, ?, ?)",
                (text, source, timestamp),
            )
            return int(cursor.lastrowid)

    def all(self) -> list[dict[str, str | int]]:
        """Return saved memories, newest first."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, text, source, created_at FROM memories ORDER BY id DESC"
            ).fetchall()
        return [
            {"id": row[0], "text": row[1], "source": row[2], "created_at": row[3]}
            for row in rows
        ]

    def search(self, query: str) -> list[dict[str, str | int]]:
        """Find memories containing a word or phrase, newest first."""
        with self._connect() as db:
            rows = db.execute(
                """SELECT id, text, source, created_at FROM memories
                   WHERE text LIKE ? COLLATE NOCASE ORDER BY id DESC""",
                (f"%{query.strip()}%",),
            ).fetchall()
        return [
            {"id": row[0], "text": row[1], "source": row[2], "created_at": row[3]}
            for row in rows
        ]

    def forget(self, memory_id: int) -> bool:
        """Delete one memory; return whether it existed."""
        with self._connect() as db:
            cursor = db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cursor.rowcount > 0

    def correct(self, memory_id: int, text: str) -> bool:
        """Correct a saved memory; return whether it existed."""
        text = text.strip()
        if not text:
            raise ValueError("A memory cannot be empty.")
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE memories SET text = ? WHERE id = ?", (text, memory_id)
            )
            return cursor.rowcount > 0


if __name__ == "__main__":
    store = MemoryStore()
    print("Pal memory is ready. Commands: add, list, find, correct, forget, quit")
    while True:
        command = input("\n> ").strip().lower()
        if command in {"quit", "exit"}:
            break
        if command == "add":
            detail = input("What should the pal remember from what you shared? ")
            memory_id = store.remember(detail)
            print(f"Saved memory #{memory_id}.")
        elif command == "list":
            memories = store.all()
            if not memories:
                print("No memories saved yet.")
            for item in memories:
                print(f"#{item['id']} — {item['text']} ({item['created_at']})")
        elif command == "find":
            phrase = input("Search for: ")
            for item in store.search(phrase):
                print(f"#{item['id']} — {item['text']}")
        elif command == "forget":
            try:
                memory_id = int(input("Memory number to delete: "))
                print("Forgotten." if store.forget(memory_id) else "No such memory.")
            except ValueError:
                print("Enter the numeric ID shown by list.")
        elif command == "correct":
            try:
                memory_id = int(input("Memory number to correct: "))
                replacement = input("What is the correct version? ")
                print("Updated." if store.correct(memory_id, replacement) else "No such memory.")
            except ValueError as error:
                print(str(error) if "cannot be empty" in str(error) else "Enter the numeric ID shown by list.")
        else:
            print("Use add, list, find, correct, forget, or quit.")

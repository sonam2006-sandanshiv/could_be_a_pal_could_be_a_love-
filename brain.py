"""Brain-like coordination: working memory, attention, and long-term recall.

This is a practical software model, not a claim that the pal has a biological
brain or subjective experience.
"""

from __future__ import annotations

import re
from typing import Any

from memory import MemoryStore


STOP_WORDS = {
    "about", "after", "again", "also", "because", "been", "being", "could",
    "does", "doing", "from", "have", "here", "into", "just", "like", "make",
    "more", "most", "much", "need", "only", "other", "over", "really", "same",
    "some", "such", "than", "that", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "under", "very", "want", "were", "what",
    "when", "where", "which", "while", "with", "would", "your", "you", "are",
    "and", "but", "for", "the", "was", "who", "why", "how", "not", "its",
}


def words(text: str) -> set[str]:
    return {
        word.casefold()
        for word in re.findall(r"[\w']+", text)
        if len(word) > 2 and word.casefold() not in STOP_WORDS
    }


class Brain:
    """Coordinates short-term context and user-shared long-term memories."""

    def __init__(self, memory: MemoryStore, history_limit: int = 12) -> None:
        self.memory = memory
        self.history_limit = history_limit

    def recall(self, current_message: str, limit: int = 8) -> list[dict[str, Any]]:
        """Attend to memories that overlap the current topic, with recent fallback."""
        memories = self.memory.all()
        query_words = words(current_message)
        ranked: list[tuple[int, int, dict[str, Any]]] = []
        for position, item in enumerate(memories):
            overlap = len(query_words & words(str(item["text"])))
            if overlap:
                ranked.append((overlap, -position, item))
        ranked.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        chosen = [entry[2] for entry in ranked[:limit]]
        chosen_ids = {item["id"] for item in chosen}
        for item in memories:
            if len(chosen) >= limit:
                break
            if item["id"] not in chosen_ids:
                chosen.append(item)
                chosen_ids.add(item["id"])
        return chosen

    def attend(self, current_message: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
        """Build model input from recent working memory and recalled memories."""
        recalled = self.recall(current_message)
        memory_notes = "\n".join(f"- {item['text']}" for item in recalled)
        if not memory_notes:
            memory_notes = "(No saved memories yet.)"
        context = {
            "role": "developer",
            "content": (
                "Long-term memories shared by the user and recalled for this turn:\n"
                f"{memory_notes}\nUse only when relevant; do not force a connection."
            ),
        }
        return [context, *history[-self.history_limit:], {"role": "user", "content": current_message}]

    def consolidate(self, candidate_memories: list[str]) -> list[str]:
        """Save new candidate memories and return only the newly stored details."""
        existing = {str(item["text"]).casefold() for item in self.memory.all()}
        saved: list[str] = []
        for text in candidate_memories:
            cleaned = text.strip()
            if cleaned and cleaned.casefold() not in existing:
                self.memory.remember(cleaned, source="extracted from a user message")
                existing.add(cleaned.casefold())
                saved.append(cleaned)
        return saved

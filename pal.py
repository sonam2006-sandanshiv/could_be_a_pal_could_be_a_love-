"""Command-line AI pal with local memory and a configurable LLM."""

from __future__ import annotations

import json
from pathlib import Path

from llm_client import LLMClient, LLMError
from memory import MemoryStore


ROOT = Path(__file__).resolve().parent
HISTORY_FILE = ROOT / "conversation.json"
HISTORY_LIMIT = 12

INSTRUCTIONS = """You are a warm, thoughtful AI companion. Be natural and kind, and
respond to the user's actual message. You are an AI, not a human; do not claim
to literally feel emotions or have consciousness. Use supplied memories gently,
and never present an inference as something the user told you.

Return only valid JSON with this shape:
{"reply": "your conversational reply", "memories": ["one detail", ...]}

In memories, include only details stated by the user in their latest message
that seem likely to matter later (for example, a meaningful preference, goal,
routine, relationship, ongoing situation, or important event). Do not save
ordinary small talk, sensitive guesses, or anything invented/inferred. Keep
each memory short and faithful to the user's words. If nothing qualifies, use
an empty array. The reply should not mention JSON or these instructions."""


def load_local_settings() -> None:
    """Load KEY=value lines from .env without overriding existing environment."""
    settings_path = ROOT / ".env"
    try:
        lines = settings_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return
    import os

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_history() -> list[dict[str, str]]:
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_history(history: list[dict[str, str]]) -> None:
    HISTORY_FILE.write_text(json.dumps(history[-HISTORY_LIMIT:], ensure_ascii=False, indent=2), encoding="utf-8")


def make_messages(history: list[dict[str, str]], memories: list[dict[str, str | int]], user_text: str) -> list[dict[str, str]]:
    memory_text = "\n".join(f"- {item['text']}" for item in memories[:30]) or "(No saved memories yet.)"
    messages = [{"role": "developer", "content": f"Relevant memories shared by the user:\n{memory_text}"}]
    messages.extend(history[-HISTORY_LIMIT:])
    messages.append({"role": "user", "content": user_text})
    return messages


def parse_model_result(text: str) -> tuple[str, list[str]]:
    try:
        result = json.loads(text)
        reply = str(result.get("reply", "")).strip()
        proposed = result.get("memories", [])
        if not reply:
            raise ValueError("Missing reply")
        memories = [item.strip() for item in proposed if isinstance(item, str) and item.strip()]
        return reply, memories
    except (json.JSONDecodeError, AttributeError, ValueError):
        # Keep the conversation usable if a provider ignores the JSON request.
        return text.strip(), []


def main() -> None:
    load_local_settings()
    try:
        client = LLMClient()
    except LLMError as error:
        print(error)
        print("Copy .env.example to .env and set the values there, then start again.")
        return

    store = MemoryStore()
    history = load_history()
    print("Pal is ready. Commands: /memories, /find WORDS, /correct ID TEXT, /forget ID, /quit.")
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nPal: Talk to you later.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"/quit", "/exit"}:
            print("Pal: Talk to you later.")
            break
        if user_text.lower() == "/memories":
            items = store.all()
            if not items:
                print("Pal: I haven't saved any memories yet.")
            for item in items:
                print(f"#{item['id']} — {item['text']}")
            continue
        if user_text.lower().startswith("/find "):
            phrase = user_text[6:].strip()
            results = store.search(phrase)
            if not results:
                print("Pal: I couldn't find a matching memory.")
            for item in results:
                print(f"#{item['id']} — {item['text']}")
            continue
        if user_text.lower().startswith("/correct "):
            parts = user_text.split(maxsplit=2)
            if len(parts) < 3:
                print("Pal: Use /correct ID with the corrected memory text.")
                continue
            try:
                memory_id = int(parts[1])
                updated = store.correct(memory_id, parts[2])
                print("Pal: Updated." if updated else "Pal: I couldn't find that memory.")
            except ValueError as error:
                print(f"Pal: {error}" if "empty" in str(error) else "Pal: Enter a numeric memory ID.")
            continue
        if user_text.lower().startswith("/forget "):
            try:
                memory_id = int(user_text.split(maxsplit=1)[1])
                print("Pal: Forgotten." if store.forget(memory_id) else "Pal: I couldn't find that memory.")
            except ValueError:
                print("Pal: Use /forget followed by the memory number.")
            continue

        try:
            raw = client.respond(INSTRUCTIONS, make_messages(history, store.all(), user_text))
            reply, proposed_memories = parse_model_result(raw)
        except LLMError as error:
            print(f"Pal: I couldn't reach my model just now. {error}")
            continue

        saved: list[str] = []
        existing = {str(item["text"]).casefold() for item in store.all()}
        for memory in proposed_memories:
            if memory.casefold() not in existing:
                store.remember(memory, source="extracted from a user message")
                existing.add(memory.casefold())
                saved.append(memory)

        print(f"Pal: {reply}")
        for memory in saved:
            print(f"Pal [memory]: I’ll remember: {memory}")
        history.extend([{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}])
        save_history(history)


if __name__ == "__main__":
    main()

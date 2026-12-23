
"""Command-line AI companion with persistent conversation history and memory."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from brain import Brain
from llm_client import LLMClient, LLMError
from memory import MemoryStore


ROOT = Path(__file__).resolve().parent
HISTORY_FILE = ROOT / "conversation.json"

HISTORY_LIMIT = 12
MAX_MEMORY_LENGTH = 500
MAX_MEMORIES_PER_RESPONSE = 10


INSTRUCTIONS = """
You are a warm, thoughtful AI companion.

PERSONALITY:
- Be natural, intelligent, conversational and empathetic.
- Respond directly to the user's actual message.
- Adapt your tone to the user's emotional state.
- Be honest when uncertain.
- Never claim to be human or to possess consciousness.

MEMORY RULES:
- Extract only information explicitly stated in the latest user message.
- Save meaningful preferences, goals, routines, relationships and ongoing projects.
- Never invent personal information or convert guesses into memories.
- Avoid saving sensitive personal information.
- Do not save ordinary small talk.
- Avoid repeating information already supplied in the conversation context.
- Keep each memory short and factual.
- Return an empty array if nothing qualifies.

OUTPUT:
Return ONLY valid JSON in this exact structure:

{
  "reply": "Your conversational response",
  "memories": ["Relevant memory 1", "Relevant memory 2"]
}
"""


# --------------------------------------------------
# ENVIRONMENT SETTINGS
# --------------------------------------------------

def load_local_settings() -> None:
    """Load .env settings without overriding existing environment variables."""

    settings_path = ROOT / ".env"

    if not settings_path.exists():
        return

    try:
        for line in settings_path.read_text(encoding="utf-8").splitlines():

            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)

            key = key.strip()
            value = value.strip().strip("\"'")

            if key and key not in os.environ:
                os.environ[key] = value

    except OSError as error:
        raise RuntimeError(
            f"Unable to read environment settings: {error}"
        ) from error


# --------------------------------------------------
# CONVERSATION HISTORY
# --------------------------------------------------

def load_history() -> list[dict[str, str]]:
    """Load and validate conversation history."""

    try:
        data = json.loads(
            HISTORY_FILE.read_text(encoding="utf-8")
        )

    except FileNotFoundError:
        return []

    except (json.JSONDecodeError, OSError) as error:
        print(f"[Warning] Could not load conversation history: {error}")
        return []

    if not isinstance(data, list):
        print("[Warning] Invalid history format. Starting fresh.")
        return []

    valid_history = []

    for item in data:

        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = item.get("content")

        if role not in {"user", "assistant"}:
            continue

        if not isinstance(content, str) or not content.strip():
            continue

        valid_history.append({
            "role": role,
            "content": content.strip()
        })

    return valid_history[-HISTORY_LIMIT:]


def save_history(history: list[dict[str, str]]) -> None:
    """
    Save history atomically.

    If writing fails, the previous history file remains intact.
    """

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    data = history[-HISTORY_LIMIT:]

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=ROOT,
            suffix=".tmp",
            delete=False
        ) as temp_file:

            json.dump(
                data,
                temp_file,
                ensure_ascii=False,
                indent=2
            )

            temp_file.flush()
            os.fsync(temp_file.fileno())

            temp_path = Path(temp_file.name)

        os.replace(temp_path, HISTORY_FILE)

    finally:

        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)


# --------------------------------------------------
# MODEL RESPONSE PARSING
# --------------------------------------------------

def parse_model_result(
    raw_text: str
) -> tuple[str, list[str]]:
    """Safely parse and validate the model's JSON response."""

    raw_text = raw_text.strip()

    if not raw_text:
        return "I didn't receive a response. Could you try again?", []

    try:

        result = json.loads(raw_text)

        if not isinstance(result, dict):
            raise ValueError("Response must be a JSON object.")

        reply = result.get("reply")

        if not isinstance(reply, str) or not reply.strip():
            raise ValueError("Missing or invalid reply.")

        proposed = result.get("memories", [])

        if not isinstance(proposed, list):
            proposed = []

        memories = []
        seen = set()

        for item in proposed:

            if not isinstance(item, str):
                continue

            item = item.strip()

            if not item or len(item) > MAX_MEMORY_LENGTH:
                continue

            # Case-insensitive duplicate prevention.
            normalized = item.casefold()

            if normalized in seen:
                continue

            seen.add(normalized)
            memories.append(item)

            if len(memories) >= MAX_MEMORIES_PER_RESPONSE:
                break

        return reply.strip(), memories

    except (json.JSONDecodeError, ValueError, TypeError):

        # Preserve a usable response if the provider ignores JSON instructions.
        return raw_text, []


# --------------------------------------------------
# TERMINAL COMMANDS
# --------------------------------------------------

def show_help() -> None:

    print("""
Pal Commands
--------------------------------
/help          Show available commands
/memories      Display saved memories
/find WORDS    Search saved memories
/correct ID    Correct a saved memory
/forget ID     Delete a saved memory
/clear         Clear conversation history
/stats         Display memory statistics
/quit          Exit Pal
--------------------------------
""")


def handle_command(
    user_text: str,
    store: MemoryStore,
    history: list[dict[str, str]]
) -> tuple[bool, list[dict[str, str]]]:
    """
    Handle CLI commands.

    Returns:
        (command_handled, updated_history)
    """

    command = user_text.strip()
    lower = command.lower()

    if lower == "/help":
        show_help()
        return True, history

    if lower == "/memories":

        items = store.all()

        if not items:
            print("Pal: No saved memories yet.")
        else:
            for item in items:
                print(f"#{item['id']} — {item['text']}")

        return True, history

    if lower.startswith("/find "):

        phrase = command[6:].strip()

        if not phrase:
            print("Pal: Enter a search phrase.")
            return True, history

        results = store.search(phrase)

        if not results:
            print("Pal: No matching memories found.")

        for item in results:
            print(f"#{item['id']} — {item['text']}")

        return True, history

    if lower.startswith("/correct "):

        parts = command.split(maxsplit=2)

        if len(parts) < 3:
            print("Pal: Usage: /correct ID NEW MEMORY TEXT")
            return True, history

        try:
            memory_id = int(parts[1])
            updated = store.correct(memory_id, parts[2])

            print(
                "Pal: Memory updated."
                if updated
                else "Pal: Memory not found."
            )

        except ValueError:
            print("Pal: Enter a valid numeric ID.")

        return True, history

    if lower.startswith("/forget "):

        parts = command.split(maxsplit=1)

        try:
            memory_id = int(parts[1])
            deleted = store.forget(memory_id)

            print(
                "Pal: Memory deleted."
                if deleted
                else "Pal: Memory not found."
            )

        except (ValueError, IndexError):
            print("Pal: Usage: /forget ID")

        return True, history

    if lower == "/clear":

        history.clear()

        try:
            save_history(history)
            print("Pal: Conversation history cleared.")

        except OSError as error:
            print(f"Pal: Could not save changes: {error}")

        return True, history

    if lower == "/stats":

        memories = store.all()

        print(f"Pal: Saved memories: {len(memories)}")
        print(f"Pal: Conversation messages: {len(history)}")

        return True, history

    return False, history


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main() -> None:

    try:
        load_local_settings()
        client = LLMClient()

    except (LLMError, RuntimeError) as error:

        print(f"Pal: Startup error: {error}")
        print("Check your .env configuration and try again.")

        return

    store = MemoryStore()

    brain = Brain(
        store,
        history_limit=HISTORY_LIMIT
    )

    history = load_history()

    print("\n" + "=" * 42)
    print("       PAL - YOUR PERSONAL AI")
    print("=" * 42)
    print("Type /help to see available commands.")
    print("Type /quit to exit.\n")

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

        handled, history = handle_command(
            user_text,
            store,
            history
        )

        if handled:
            continue

        try:

            context = brain.attend(
                user_text,
                history
            )

            raw_response = client.respond(
                INSTRUCTIONS,
                context
            )

            reply, proposed_memories = parse_model_result(
                raw_response
            )

        except LLMError as error:

            print(f"Pal: Model connection failed: {error}")
            continue

        except Exception as error:

            print(f"Pal: Unexpected error: {error}")
            continue

        # Save relevant memories.
        try:

            saved = brain.consolidate(
                proposed_memories
            )

        except Exception as error:

            print(f"[Warning] Memory saving failed: {error}")
            saved = []

        print(f"\nPal: {reply}")

        for memory in saved or []:
            print(f"Pal [memory]: Saved — {memory}")

        # Update conversation history.
        history.extend([
            {
                "role": "user",
                "content": user_text
            },
            {
                "role": "assistant",
                "content": reply
            }
        ])

        try:
            save_history(history)

        except OSError as error:
            print(f"[Warning] Could not save history: {error}")


if __name__ == "__main__":
    main()

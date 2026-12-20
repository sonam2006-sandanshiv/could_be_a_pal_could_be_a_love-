"""Minimal OpenAI Responses API client using only Python's standard library."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self) -> None:
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "").strip()
        if not self.api_key:
            raise LLMError("Set OPENAI_API_KEY before starting the pal.")
        if not self.model:
            raise LLMError("Set LLM_MODEL to a model available to your API account.")

    def respond(self, instructions: str, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self.model,
            "instructions": instructions,
            "input": messages,
        }
        request = Request(
            f"{self.base_url}/responses",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=90) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1000]
            raise LLMError(f"The model API returned HTTP {error.code}: {detail}") from error
        except URLError as error:
            raise LLMError(f"Could not reach the model API: {error.reason}") from error
        except (TimeoutError, json.JSONDecodeError) as error:
            raise LLMError("The model API did not return a usable response.") from error

        # Responses API returns output items containing content blocks.
        parts: list[str] = []
        for item in result.get("output", []):
            for block in item.get("content", []):
                if block.get("type") == "output_text":
                    parts.append(block.get("text", ""))
        if not parts:
            raise LLMError("The model returned no text. Check the chosen model and API access.")
        return "\n".join(parts).strip()

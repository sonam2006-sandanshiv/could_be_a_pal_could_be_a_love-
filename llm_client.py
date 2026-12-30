
"""
Pal - Local LLM Engine
---------------------
A configurable local LLM client powered by Ollama.

Features:
- Native Ollama Chat API integration
- Structured conversation history
- Streaming and non-streaming responses
- Model availability and health checks
- Configurable generation parameters
- Custom Ollama server URL
- Request validation and error handling
- Response metadata and performance statistics

No cloud API required.
"""

from __future__ import annotations

import json
import os
import time

from collections.abc import Iterator
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMError(RuntimeError):
    """Base exception for local LLM errors."""


class LLMConnectionError(LLMError):
    """Raised when Ollama cannot be reached."""


class LLMResponseError(LLMError):
    """Raised when Ollama returns an invalid response."""


class LLMClient:
    """Communicates with locally hosted Ollama models."""

    VALID_ROLES = {
        "system",
        "developer",
        "user",
        "assistant",
        "tool",
    }

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        timeout: int | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        keep_alive: str = "5m",
    ) -> None:

        self.model = (
            model or os.getenv("LLM_MODEL", "qwen2.5:3b")
        ).strip()

        self.base_url = (
            base_url or os.getenv(
                "OLLAMA_HOST",
                "http://localhost:11434"
            )
        ).rstrip("/")

        self.timeout = timeout or int(
            os.getenv("LLM_TIMEOUT", "180")
        )

        self.temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("LLM_TEMPERATURE", "0.7"))
        )

        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else int(os.getenv("LLM_MAX_TOKENS", "512"))
        )

        self.keep_alive = keep_alive

        self.last_response: dict[str, Any] = {}
        self.last_request_duration = 0.0

        if not self.model:
            raise ValueError("A model name is required.")

        if not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")

        if self.timeout <= 0 or self.max_tokens <= 0:
            raise ValueError("Timeout and max_tokens must be positive.")

        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("Invalid Ollama server URL.")

    # --------------------------------------------------
    # CONNECTION MANAGEMENT
    # --------------------------------------------------

    def _request(
        self,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:

        """Send an HTTP request to the Ollama server."""

        url = f"{self.base_url}{endpoint}"

        data = None

        if payload is not None:
            data = json.dumps(payload).encode("utf-8")

        request = Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST" if data is not None else "GET",
        )

        try:
            with urlopen(
                request,
                timeout=timeout or self.timeout
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

                if not isinstance(result, dict):
                    raise LLMResponseError(
                        "Unexpected response format from Ollama."
                    )

                return result

        except HTTPError as error:
            details = error.read().decode(
                "utf-8", errors="replace"
            )

            raise LLMError(
                f"Ollama HTTP error {error.code}: {details}"
            ) from error

        except (URLError, TimeoutError, OSError) as error:
            raise LLMConnectionError(
                f"Could not connect to Ollama: {error}"
            ) from error

        except json.JSONDecodeError as error:
            raise LLMResponseError(
                "Ollama returned invalid JSON."
            ) from error

    def is_available(self) -> bool:
        """Check whether the Ollama server is responding."""

        try:
            self._request("/api/version", timeout=5)
            return True
        except LLMError:
            return False

    def list_models(self) -> list[str]:
        """Return names of locally installed models."""

        result = self._request("/api/tags")

        models = result.get("models", [])

        return [
            item["name"]
            for item in models
            if isinstance(item, dict) and item.get("name")
        ]

    def model_available(self) -> bool:
        """Check whether the configured model is installed."""

        return self.model in self.list_models()

    def check_connection(self) -> dict[str, Any]:
        """Return a diagnostic report for the LLM engine."""

        try:
            version = self._request(
                "/api/version",
                timeout=5
            )

            models = self.list_models()

            return {
                "connected": True,
                "version": version.get("version", "Unknown"),
                "model": self.model,
                "model_available": self.model in models,
                "installed_models": models,
            }

        except LLMError as error:
            return {
                "connected": False,
                "model": self.model,
                "error": str(error),
            }

    # --------------------------------------------------
    # MESSAGE VALIDATION
    # --------------------------------------------------

    def _prepare_messages(
        self,
        instructions: str,
        messages: list[dict[str, str]],
    ) -> list[dict[str, str]]:

        """Validate and normalize conversation messages."""

        prepared = []

        if instructions and instructions.strip():
            prepared.append({
                "role": "system",
                "content": instructions.strip(),
            })

        for message in messages:

            if not isinstance(message, dict):
                raise ValueError("Each message must be a dictionary.")

            role = message.get("role")
            content = message.get("content")

            if role not in self.VALID_ROLES:
                raise ValueError(f"Unsupported message role: {role}")

            if not isinstance(content, str):
                raise ValueError("Message content must be a string.")

            if not content.strip():
                continue

            # Ollama supports system, user, assistant and tool.
            # Developer instructions are represented as system messages.
            normalized_role = (
                "system" if role == "developer" else role
            )

            prepared.append({
                "role": normalized_role,
                "content": content.strip(),
            })

        if not any(
            item["role"] == "user"
            for item in prepared
        ):
            raise ValueError("At least one user message is required.")

        return prepared

    # --------------------------------------------------
    # GENERATION
    # --------------------------------------------------

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        stream: bool,
    ) -> dict[str, Any]:

        return {
            "model": self.model,
            "messages": messages,
            "stream": stream,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

    def stream_response(
        self,
        instructions: str,
        messages: list[dict[str, str]],
    ) -> Iterator[str]:

        """
        Generate a response incrementally.

        Yields text chunks as they arrive from Ollama.
        """

        prepared = self._prepare_messages(
            instructions,
            messages
        )

        payload = self._build_payload(
            prepared,
            stream=True
        )

        request = Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/x-ndjson",
            },
            method="POST",
        )

        start_time = time.perf_counter()
        chunks = []
        metadata = {}

        try:
            with urlopen(
                request,
                timeout=self.timeout
            ) as response:

                for raw_line in response:

                    if not raw_line.strip():
                        continue

                    try:
                        event = json.loads(
                            raw_line.decode("utf-8")
                        )
                    except json.JSONDecodeError as error:
                        raise LLMResponseError(
                            "Invalid streaming response from Ollama."
                        ) from error

                    content = (
                        event.get("message", {}).get("content", "")
                    )

                    if content:
                        chunks.append(content)
                        yield content

                    if event.get("done"):
                        metadata = event

            if not chunks:
                raise LLMResponseError(
                    "The model returned an empty response."
                )

            self.last_request_duration = (
                time.perf_counter() - start_time
            )

            self.last_response = {
                "model": metadata.get("model", self.model),
                "duration_seconds": round(
                    self.last_request_duration, 3
                ),
                "total_duration_ns": metadata.get("total_duration"),
                "prompt_tokens": metadata.get("prompt_eval_count"),
                "response_tokens": metadata.get("eval_count"),
                "response": "".join(chunks),
            }

        except HTTPError as error:
            details = error.read().decode(
                "utf-8", errors="replace"
            )

            raise LLMError(
                f"Ollama HTTP error {error.code}: {details}"
            ) from error

        except (URLError, TimeoutError, OSError) as error:
            raise LLMConnectionError(
                f"Generation failed: {error}"
            ) from error

    def respond(
        self,
        instructions: str,
        messages: list[dict[str, str]],
    ) -> str:

        """Generate a complete response (non-streaming interface)."""

        prepared = self._prepare_messages(
            instructions,
            messages
        )

        payload = self._build_payload(
            prepared,
            stream=False
        )

        start_time = time.perf_counter()

        result = self._request(
            "/api/chat",
            payload
        )

        response = result.get("message", {}).get("content", "")

        if not isinstance(response, str) or not response.strip():
            raise LLMResponseError(
                "The local model returned an empty response."
            )

        self.last_request_duration = (
            time.perf_counter() - start_time
        )

        self.last_response = {
            "model": result.get("model", self.model),
            "duration_seconds": round(
                self.last_request_duration, 3
            ),
            "total_duration_ns": result.get("total_duration"),
            "prompt_tokens": result.get("prompt_eval_count"),
            "response_tokens": result.get("eval_count"),
            "response": response.strip(),
        }

        return response.strip()

    def get_last_response_stats(self) -> dict[str, Any]:
        """Return performance statistics from the last generation."""

        return dict(self.last_response)

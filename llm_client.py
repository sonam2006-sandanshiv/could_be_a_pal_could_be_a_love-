
"""Local LLM client using Ollama. No cloud API required."""

from __future__ import annotations

import os
import subprocess


class LLMError(RuntimeError):
    pass


class LLMClient:

    def __init__(self) -> None:
        self.model = os.getenv("LLM_MODEL", "qwen2.5:3b").strip()

        if not self.model:
            raise LLMError("Set LLM_MODEL to a valid local model.")

        if not self._ollama_available():
            raise LLMError(
                "Ollama is not installed or is not available in PATH."
            )

    @staticmethod
    def _ollama_available() -> bool:
        try:
            subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            return True
        except (FileNotFoundError, subprocess.SubprocessError):
            return False

    def respond(
        self,
        instructions: str,
        messages: list[dict[str, str]],
    ) -> str:

        conversation = "\n".join(
            f"{message['role']}: {message['content']}"
            for message in messages
        )

        prompt = (
            f"Instructions:\n{instructions}\n\n"
            f"Conversation:\n{conversation}\n\n"
            "Respond naturally as the assistant."
        )

        try:
            result = subprocess.run(
                [
                    "ollama",
                    "run",
                    self.model,
                    prompt,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
                check=True,
            )

            response = result.stdout.strip()

            if not response:
                raise LLMError("The local model returned an empty response.")

            return response

        except subprocess.TimeoutExpired as error:
            raise LLMError("The local model took too long to respond.") from error

        except subprocess.CalledProcessError as error:
            raise LLMError(
                f"Local model failed: {error.stderr.strip()}"
            ) from error

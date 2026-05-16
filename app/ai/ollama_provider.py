"""
OllamaProvider — open-source LLM integration via the Ollama REST API.

Supports any model available through Ollama (Mistral, Llama 3, Phi-3, etc.).

Setup:
  1. Install Ollama: https://ollama.ai
  2. Pull a model:   ollama pull mistral
  3. Start server:   ollama serve
  4. Set in .env:    OLLAMA_MODEL=mistral
  5. Swap provider in main.py: OllamaProvider() instead of GeminiProvider()
"""
import json
from typing import Any, Dict, Optional

import requests

from app.ai.base import BaseLLMProvider
from app.utils.logger import app_logger

RESPONSE_MODES: Dict[str, str] = {
    "concise":        "Be brief and direct — respond in 1-2 sentences.",
    "detailed":       "Provide a thorough, well-structured answer with examples.",
    "conversational": "Be friendly, warm, and conversational.",
}


class OllamaProvider(BaseLLMProvider):
    """Runs open-source LLMs locally via the Ollama REST API."""

    _DEFAULT_HOST    = "http://localhost:11434"
    _DEFAULT_MODEL   = "mistral"
    _TIMEOUT_SECONDS = 60

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        host:  str = _DEFAULT_HOST,
        default_mode: str = "conversational",
    ):
        self.model        = model
        self.host         = host
        self.default_mode = default_mode
        app_logger.info(f"[Ollama] Initialised (model={model}, host={host})")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        context: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> str:
        resolved_mode = mode or self.default_mode
        mode_hint     = RESPONSE_MODES.get(resolved_mode, RESPONSE_MODES["conversational"])
        system        = f"{system_instruction or ''}\n{mode_hint}".strip()
        full_prompt   = self._build_prompt(prompt, system, context)

        payload = {
            "model":  self.model,
            "prompt": full_prompt,
            "stream": False,
        }

        try:
            response = requests.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=self._TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            text = response.json().get("response", "").strip()
            app_logger.debug(f"[Ollama] OK: {text[:80]}...")
            return text

        except requests.ConnectionError:
            app_logger.error("[Ollama] Connection refused — is Ollama running? Try: ollama serve")
            return "⚠️ Could not reach Ollama. Please run `ollama serve` and try again."

        except requests.Timeout:
            app_logger.error("[Ollama] Request timed out.")
            return "⚠️ Ollama took too long to respond. Try a smaller model."

        except Exception as exc:
            app_logger.error(f"[Ollama] Unexpected error: {exc}")
            return "I'm sorry, something went wrong with the local model."

    def get_structured_response(self, prompt: str, schema: Any) -> Dict[str, Any]:
        augmented = f"{prompt}\n\nReturn valid JSON matching this schema: {schema}\nJSON only, no commentary."
        raw = self.generate_response(augmented, mode="concise")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            app_logger.warning("[Ollama] Response was not valid JSON.")
            return {"raw": raw}

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _build_prompt(self, prompt: str, system: str, context: Optional[str]) -> str:
        parts = []
        if system:
            parts.append(f"[SYSTEM]\n{system}")
        if context:
            parts.append(f"[CONVERSATION SO FAR]\n{context}")
        parts.append(f"[USER]\n{prompt}")
        return "\n\n".join(parts)

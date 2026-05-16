"""
GeminiProvider — Gemini 1.5 Flash via the current google-genai SDK.

Uses the new `google.genai` client (replaces the deprecated `google-generativeai`).
"""
import time
from typing import Any, Dict, Optional

from google import genai
from google.genai import types
from google.genai import errors as genai_errors

from app.ai.base import BaseLLMProvider
from app.config.config import settings
from app.utils.logger import app_logger

RESPONSE_MODES: Dict[str, str] = {
    "concise":        "Be brief and direct — respond in 1-2 sentences.",
    "detailed":       "Provide a thorough, well-structured answer with examples.",
    "conversational": "Be friendly, warm, and conversational.",
}


class GeminiProvider(BaseLLMProvider):
    """Google Gemini 1.5 Flash LLM provider (google-genai SDK)."""

    _MAX_RETRIES = 3
    _BASE_DELAY  = 2.0     # seconds; doubled per retry

    def __init__(self, default_mode: str = "conversational"):
        api_key = settings.get_api_key()
        self._client      = genai.Client(api_key=api_key)
        self._model_name  = "gemini-2.5-flash-lite"
        self.default_mode = default_mode
        app_logger.info(f"[Gemini] Initialised ({self._model_name}, mode={default_mode})")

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
        system        = self._build_system(system_instruction, resolved_mode)
        full_prompt   = self._build_prompt(prompt, context)

        config = types.GenerateContentConfig(system_instruction=system)

        delay = self._BASE_DELAY
        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=full_prompt,
                    config=config,
                )
                text = response.text.strip()
                app_logger.debug(f"[Gemini] OK (attempt {attempt}): {text[:80]}...")
                return text

            except genai_errors.ClientError as exc:
                # 429 = quota/rate-limit; other 4xx = bad request (don't retry)
                if "429" in str(exc) or "quota" in str(exc).lower():
                    app_logger.warning(f"[Gemini] Rate-limited (attempt {attempt}): {exc}")
                    if attempt < self._MAX_RETRIES:
                        time.sleep(delay)
                        delay *= 2
                    else:
                        return "⚠️ I'm currently rate-limited. Please try again in a moment."
                else:
                    app_logger.error(f"[Gemini] Client error (not retrying): {exc}")
                    return "I'm sorry, your request could not be processed."

            except genai_errors.ServerError as exc:
                app_logger.warning(f"[Gemini] Server unavailable (attempt {attempt}): {exc}")
                if attempt < self._MAX_RETRIES:
                    time.sleep(delay)
                    delay *= 2
                else:
                    return "⚠️ Gemini service is temporarily unavailable."

            except Exception as exc:
                app_logger.error(f"[Gemini] Unexpected error: {exc}")
                return "I'm sorry, something went wrong. Please try again."

        return "Unable to generate a response at this time."

    def get_structured_response(self, prompt: str, schema: Any) -> Dict[str, Any]:
        import json
        augmented = (
            f"{prompt}\n\n"
            f"Return ONLY valid JSON matching this schema (no commentary): {schema}"
        )
        raw = self.generate_response(augmented, mode="concise")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            app_logger.warning("[Gemini] Structured response was not valid JSON.")
            return {"raw": raw}

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _build_system(self, override: Optional[str], mode: str) -> str:
        mode_hint = RESPONSE_MODES.get(mode, RESPONSE_MODES["conversational"])
        base = (
            "You are a highly capable Voice AI Assistant. "
            "You help users with notes, reminders, questions, and general queries. "
            f"{mode_hint}"
        )
        return f"{base}\n\n{override}" if override else base

    def _build_prompt(self, prompt: str, context: Optional[str]) -> str:
        if context:
            return f"[Conversation so far]\n{context}\n\n[User]\n{prompt}"
        return prompt

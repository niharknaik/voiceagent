"""
IntentRouter — Hybrid intent classification.

Priority order:
  1. Regex signal map  (fast, deterministic)
  2. Keyword fallback  (covers common edge cases)
  3. Gemini LLM        (fallback for anything ambiguous)
"""
from typing import Dict, List, Optional

from app.intents.models import Intent, IntentResult
from app.ai.base import BaseLLMProvider
from app.utils.logger import app_logger


class IntentRouter:
    """Classifies user text into a structured IntentResult."""

    # Map regex signal names → intents
    _SIGNAL_MAP: Dict[str, Intent] = {
        "greeting":           Intent.GREETING,
        "farewell":           Intent.FAREWELL,
        "save_note_command":  Intent.SAVE_NOTE,
        "task_command":       Intent.SHOW_TASKS,
        "reminder_command":   Intent.REMINDER,
        "summarize_command":  Intent.SUMMARIZE,
        "search_command":     Intent.SEARCH,
    }

    # Simple keyword→intent for fast fallback
    _KEYWORD_MAP: Dict[str, Intent] = {
        "analytics":   Intent.ANALYTICS,
        "statistics":  Intent.ANALYTICS,
        "report":      Intent.ANALYTICS,
        "search":      Intent.SEARCH,
        "find":        Intent.SEARCH,
        "summarize":   Intent.SUMMARIZE,
    }

    def __init__(self, llm_provider: Optional[BaseLLMProvider] = None):
        self.llm = llm_provider

    def classify(self, text: str, signals: List[str]) -> IntentResult:
        """
        Args:
            text:    Cleaned user input.
            signals: Intent-signal names found by RegexProcessor.

        Returns:
            IntentResult
        """
        # --- Stage 1: Regex signal map ---
        for signal in signals:
            if signal in self._SIGNAL_MAP:
                intent = self._SIGNAL_MAP[signal]
                app_logger.info(f"[IntentRouter] rule_based → {intent}")
                return IntentResult(
                    intent=intent,
                    confidence=0.92,
                    method="rule_based",
                    signals=signals,
                )

        # --- Stage 2: Keyword scan ---
        text_lower = text.lower()
        for keyword, intent in self._KEYWORD_MAP.items():
            if keyword in text_lower:
                app_logger.info(f"[IntentRouter] keyword → {intent}")
                return IntentResult(
                    intent=intent,
                    confidence=0.75,
                    method="rule_based",
                    signals=signals,
                )

        # --- Stage 3: LLM fallback ---
        if self.llm:
            intent_names = [i.value for i in Intent]
            prompt = (
                f"Classify the following user query into exactly one intent from this list:\n"
                f"{intent_names}\n\n"
                f"Query: \"{text}\"\n\n"
                f"Respond with only the intent name."
            )
            try:
                raw = self.llm.generate_response(prompt).strip().lower()
                for intent in Intent:
                    if intent.value in raw:
                        app_logger.info(f"[IntentRouter] llm → {intent}")
                        return IntentResult(
                            intent=intent,
                            confidence=0.70,
                            method="llm",
                            signals=signals,
                        )
            except Exception as exc:
                app_logger.error(f"[IntentRouter] LLM failed: {exc}")

        # --- Stage 4: Default ---
        app_logger.warning("[IntentRouter] Defaulting to QUESTION_ANSWER")
        return IntentResult(
            intent=Intent.QUESTION_ANSWER,
            confidence=0.40,
            method="fallback",
            signals=signals,
        )

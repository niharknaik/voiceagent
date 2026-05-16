"""
Enterprise-grade RegexProcessor.

Responsibilities:
  - Entity extraction using all registered patterns
  - Confidence scoring per entity type
  - Intent signal detection for the router
  - Text sanitization
  - Validation helpers (email, phone)
"""
import re
from collections import defaultdict
from typing import Dict, List, Any

from app.regex_engine.patterns import PATTERNS, INTENT_SIGNAL_PATTERNS, RegexPattern
from app.utils.logger import app_logger


class RegexProcessor:
    """Processes raw text through the full regex pipeline."""

    def __init__(self):
        # Patterns sorted by priority (ascending = highest priority first)
        self._patterns: List[RegexPattern] = sorted(PATTERNS, key=lambda p: p.priority)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Run all patterns against `text`.

        Returns:
            {
                "entities": { pattern_name: [match, ...] },
                "confidence": { pattern_name: float }
            }
        """
        raw: Dict[str, List[str]] = defaultdict(list)

        for pattern in self._patterns:
            try:
                matches = pattern.compiled.findall(text)
                # findall returns strings for single groups, tuples for multiple
                clean = [m if isinstance(m, str) else m[0] for m in matches if m]
                if clean:
                    raw[pattern.name].extend(clean)
                    app_logger.debug(f"[Regex:{pattern.name}] → {clean}")
            except Exception as exc:
                app_logger.warning(f"Pattern '{pattern.name}' raised: {exc}")

        return {
            "entities": dict(raw),
            "confidence": self._score_confidence(raw),
        }

    def get_intent_signals(self, text: str) -> List[str]:
        """
        Return names of intent-signal patterns found in `text`.
        Used by IntentRouter before calling the LLM.
        """
        signals: List[str] = []
        for pattern in self._patterns:
            if pattern.name in INTENT_SIGNAL_PATTERNS:
                if pattern.compiled.search(text):
                    signals.append(pattern.name)
        return signals

    def clean_text(self, text: str) -> str:
        """Collapse whitespace and strip leading/trailing spaces."""
        return re.sub(r"\s+", " ", text).strip()

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    def validate_email(self, email: str) -> bool:
        pattern = re.compile(
            r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
        )
        return bool(pattern.match(email.strip()))

    def validate_phone(self, phone: str) -> bool:
        digits = re.sub(r"\D", "", phone)
        return 10 <= len(digits) <= 15

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _score_confidence(self, entities: Dict[str, List]) -> Dict[str, float]:
        """Simple heuristic: each match adds 0.5 confidence, capped at 1.0."""
        return {name: min(1.0, len(matches) * 0.5) for name, matches in entities.items()}

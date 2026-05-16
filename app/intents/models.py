"""
Data models for the intent layer.
Uses Python Enum and dataclasses as required by the coding standards.
"""
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Any


class Intent(str, Enum):
    GREETING         = "greeting"
    SAVE_NOTE        = "save_note"
    SHOW_TASKS       = "show_tasks"
    SUMMARIZE        = "summarize"
    REMINDER         = "reminder"
    QUESTION_ANSWER  = "question_answering"
    SEARCH           = "search"
    ANALYTICS        = "analytics"
    FAREWELL         = "farewell"
    UNKNOWN          = "unknown"


@dataclass
class IntentResult:
    intent:     Intent
    confidence: float           # 0.0 – 1.0
    method:     str             # "rule_based" | "llm" | "fallback"
    signals:    List[str]       = field(default_factory=list)
    metadata:   Dict[str, Any]  = field(default_factory=dict)

    def __str__(self) -> str:
        return f"<Intent={self.intent.value} conf={self.confidence:.2f} via={self.method}>"

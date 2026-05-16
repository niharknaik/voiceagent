"""
ConversationMemory — manages in-session context using a deque (collections).

Design:
  - Fixed-size rolling window via collections.deque
  - Provides LLM-ready context string
  - Tracks message count and turn number
"""
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class Message:
    role:    str   # "user" | "assistant"
    content: str
    turn:    int   = 0


class ConversationMemory:
    """Rolling window conversation history backed by collections.deque."""

    def __init__(self, max_turns: int = 10):
        # deque automatically drops oldest messages beyond maxlen
        self._history: deque[Message] = deque(maxlen=max_turns * 2)
        self._turn: int = 0

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_user(self, content: str) -> None:
        self._turn += 1
        self._history.append(Message(role="user", content=content, turn=self._turn))

    def add_assistant(self, content: str) -> None:
        self._history.append(Message(role="assistant", content=content, turn=self._turn))

    def clear(self) -> None:
        self._history.clear()
        self._turn = 0

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_messages(self) -> List[Message]:
        return list(self._history)

    def get_context_string(self) -> str:
        """Format history for LLM system prompt injection."""
        lines = []
        for msg in self._history:
            prefix = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{prefix}: {msg.content}")
        return "\n".join(lines)

    def get_last_n(self, n: int = 3) -> List[Message]:
        messages = list(self._history)
        return messages[-n:] if messages else []

    @property
    def turn_count(self) -> int:
        return self._turn

    @property
    def history(self) -> List[Dict]:
        """Serialize for Streamlit display."""
        return [{"role": m.role, "content": m.content} for m in self._history]

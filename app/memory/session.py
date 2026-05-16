"""
Session management.
Each app session gets a unique UUID so conversations can be grouped.
"""
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Session:
    session_id:  str      = field(default_factory=lambda: str(uuid.uuid4()))
    started_at:  str      = field(default_factory=lambda: datetime.now().isoformat())
    user_alias:  str      = "user"
    pending_action: Optional[str] = None   # tracks multi-turn agentic state

    def reset_pending(self):
        self.pending_action = None


class SessionManager:
    """Creates and retrieves Session objects. One session per Streamlit session."""

    def __init__(self):
        self._sessions: dict[str, Session] = {}

    def create_session(self) -> Session:
        s = Session()
        self._sessions[s.session_id] = s
        return s

    def get_session(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: Optional[str] = None) -> Session:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        return self.create_session()

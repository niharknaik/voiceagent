"""
ConversationRecord — single data model for every interaction.
Stored to CSV and XLSX.
"""
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, Any


@dataclass
class ConversationRecord:
    user_input:        str
    cleaned_text:      str
    detected_intent:   str
    extracted_entities: str          # JSON string of entity dict
    ai_response:       str
    session_id:        str
    timestamp:         str  = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    response_time_ms:  float = 0.0
    confidence:        float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

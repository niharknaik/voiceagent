"""
Centralized registry of all Regex patterns.
Each pattern is a dataclass with name, regex, priority, and a compiled form.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set
import re


@dataclass
class RegexPattern:
    name: str
    pattern: str
    priority: int         # Lower = checked first
    description: str
    compiled: re.Pattern = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.compiled = re.compile(self.pattern, re.IGNORECASE | re.UNICODE)


# All patterns required by the hackathon spec
PATTERNS: List[RegexPattern] = [
    RegexPattern(
        name="greeting",
        pattern=(
            r'\b(hello|hi+|hey|good\s+(?:morning|afternoon|evening|night)|'
            r'howdy|what\'s\s+up|whats\s+up|greetings|namaste|sup)\b'
        ),
        priority=1,
        description="Detects user greetings",
    ),
    RegexPattern(
        name="farewell",
        pattern=r'\b(bye|goodbye|see\s+you|farewell|take\s+care|later|ciao|quit|exit|stop)\b',
        priority=2,
        description="Detects farewells and exit signals",
    ),
    RegexPattern(
        name="email",
        pattern=r'\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b',
        priority=3,
        description="Extracts valid email addresses",
    ),
    RegexPattern(
        name="phone",
        pattern=r'(?:\+\d{1,3}[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}',
        priority=4,
        description="Extracts phone numbers (multiple formats)",
    ),
    RegexPattern(
        name="date_iso",
        pattern=r'\b\d{4}[-/]\d{2}[-/]\d{2}\b',
        priority=5,
        description="Extracts ISO 8601 dates (YYYY-MM-DD)",
    ),
    RegexPattern(
        name="date_natural",
        pattern=(
            r'\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|'
            r'jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'
            r'\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{4}\b'
        ),
        priority=6,
        description="Extracts natural language dates",
    ),
    RegexPattern(
        name="time",
        pattern=r'\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?\b',
        priority=7,
        description="Extracts time expressions",
    ),
    RegexPattern(
        name="url",
        pattern=r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+(?:/[^\s]*)?',
        priority=8,
        description="Extracts URLs",
    ),
    RegexPattern(
        name="save_note_command",
        pattern=(
            r'\b(?:save|store|note\s+down|keep|remember|write\s+down|record)\s+'
            r'(?:this|the|a|my)?\s*(?:note|message|info|information|text|reminder)?\b'
        ),
        priority=9,
        description="Detects save/note commands",
    ),
    RegexPattern(
        name="task_command",
        pattern=r'\b(?:show|list|display|get|view|what\s+are)\s+(?:my\s+)?(?:tasks?|todos?|reminders?|schedule)\b',
        priority=10,
        description="Detects task listing commands",
    ),
    RegexPattern(
        name="reminder_command",
        pattern=r'\b(?:remind\s+me|set\s+(?:a\s+)?reminder|alert\s+me|don\'t\s+let\s+me\s+forget)\b',
        priority=11,
        description="Detects reminder set commands",
    ),
    RegexPattern(
        name="summarize_command",
        pattern=r'\b(?:summarize|summarise|summary|tldr|tl;dr|in\s+brief|condense|shorten)\b',
        priority=12,
        description="Detects summarization requests",
    ),
    RegexPattern(
        name="search_command",
        pattern=r'\b(?:search|find|look\s+up|lookup|query)\s+(?:for\s+)?',
        priority=13,
        description="Detects search/find commands",
    ),
    RegexPattern(
        name="currency",
        pattern=r'(?:USD|INR|EUR|GBP|₹|\$|€|£)\s*\d+(?:,\d{3})*(?:\.\d{2})?',
        priority=14,
        description="Extracts currency amounts",
    ),
    RegexPattern(
        name="priority_keyword",
        pattern=r'\b(?:urgent|important|critical|asap|priority|immediately|deadline)\b',
        priority=15,
        description="Extracts priority/urgency keywords",
    ),
    RegexPattern(
        name="question",
        pattern=r'^(?:who|what|where|when|why|how|which|whose|whom)\b.+\??$',
        priority=16,
        description="Detects question-form queries",
    ),
]

# Fast-access dict by name
PATTERN_MAP: Dict[str, RegexPattern] = {p.name: p for p in PATTERNS}

# Patterns that act as intent signals
INTENT_SIGNAL_PATTERNS: Set[str] = {
    "greeting", "farewell", "save_note_command",
    "task_command", "reminder_command", "summarize_command", "search_command",
}

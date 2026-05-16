"""
ActionExecutor — core agentic behavior.

Fixes applied:
  - Full type annotations on __init__ (Bug #9)
  - Entity shape normalised: handlers receive flat entity dict,
    not the wrapper {"entities": ..., "confidence": ...} (Bug #4)
  - _resolve_pending updated to match normalised shape
"""
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Any, List, Optional

from app.ai.base import BaseLLMProvider
from app.intents.models import Intent, IntentResult
from app.memory.conversation import ConversationMemory
from app.storage.handler import StorageHandler
from app.utils.logger import app_logger


@dataclass
class ActionResult:
    """Result returned to WorkflowManager after executing an action."""
    handled:         bool           = False
    pre_response:    Optional[str]  = None
    needs_followup:  bool           = False
    followup_prompt: str            = ""
    data:            Dict[str, Any] = field(default_factory=dict)


class ActionExecutor:
    """
    Dispatches each intent to a dedicated handler.

    Conditional agentic flows:
      - "Save this note" with no content  → asks what to save
      - "Set a reminder" with no date     → asks when
      - "Show today's tasks"              → retrieves saved tasks
      - "Summarize this message"          → summarises conversation context
    """

    def __init__(
        self,
        storage: StorageHandler,          # Fix #9 — typed
        llm:     BaseLLMProvider,
        memory:  ConversationMemory,
    ) -> None:
        self.storage = storage
        self.llm     = llm
        self.memory  = memory

        self._dispatch: Dict[Intent, Callable] = {
            Intent.GREETING:        self._handle_greeting,
            Intent.FAREWELL:        self._handle_farewell,
            Intent.SAVE_NOTE:       self._handle_save_note,
            Intent.SHOW_TASKS:      self._handle_show_tasks,
            Intent.SUMMARIZE:       self._handle_summarize,
            Intent.REMINDER:        self._handle_reminder,
            Intent.SEARCH:          self._handle_search,
            Intent.ANALYTICS:       self._handle_analytics,
            Intent.QUESTION_ANSWER: self._handle_qa,
            Intent.UNKNOWN:         self._handle_unknown,
        }

    def execute(
        self,
        intent_result: IntentResult,
        text:     str,
        entities: Dict[str, List[str]],   # Fix #4 — flat entity dict only
        session,
    ) -> ActionResult:
        """Route to the appropriate handler."""
        if session.pending_action:
            return self._resolve_pending(session, text, entities)

        handler = self._dispatch.get(intent_result.intent, self._handle_unknown)
        return handler(text, entities, session)

    # ------------------------------------------------------------------
    # Handlers — entities is the flat {entity_name: [matches]} dict
    # ------------------------------------------------------------------

    def _handle_greeting(self, text: str, entities: Dict, session) -> ActionResult:
        return ActionResult(
            handled=True,
            pre_response="👋 Hello! I'm your Voice AI Assistant. How can I help you today?",
        )

    def _handle_farewell(self, text: str, entities: Dict, session) -> ActionResult:
        return ActionResult(
            handled=True,
            pre_response="👋 Goodbye! Have a great day!",
        )

    def _handle_save_note(self, text: str, entities: Dict, session) -> ActionResult:
        note_content = re.sub(
            r'\b(save|store|note\s+down|keep|remember|write\s+down|record)\s+'
            r'(this|the|a|my)?\s*(note|message|info|information|text|reminder)?\b',
            '', text, flags=re.IGNORECASE,
        ).strip(" :.,-")

        if not note_content:
            session.pending_action = "save_note"
            return ActionResult(
                needs_followup=True,
                followup_prompt="What would you like me to save as a note?",
            )

        self.storage.save_note(note_content)
        return ActionResult(handled=True, pre_response=f"✅ Note saved: **\"{note_content}\"**")

    def _handle_show_tasks(self, text: str, entities: Dict, session) -> ActionResult:
        tasks = self.storage.get_tasks()
        if not tasks:
            return ActionResult(handled=True, pre_response="📭 You have no tasks saved yet.")
        task_list = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(tasks))
        return ActionResult(handled=True, pre_response=f"📋 **Your saved tasks/notes:**\n{task_list}")

    def _handle_summarize(self, text: str, entities: Dict, session) -> ActionResult:
        context = self.memory.get_context_string()
        if not context:
            return ActionResult(handled=True, pre_response="ℹ️ No conversation context to summarise yet.")
        prompt = (
            "Summarise the following conversation in 3 concise bullet points:\n\n"
            f"{context}\n\nSummary:"
        )
        try:
            summary = self.llm.generate_response(prompt, mode="concise")
            return ActionResult(handled=True, pre_response=f"📝 **Summary:**\n{summary}")
        except Exception as exc:
            app_logger.error(f"[Action:summarize] {exc}")
            return ActionResult(handled=False)

    def _handle_reminder(self, text: str, entities: Dict, session) -> ActionResult:
        # Fix #4 — entities is now the flat dict, no inner .get("entities") needed
        dates = entities.get("date_iso", []) + entities.get("date_natural", [])
        times = entities.get("time", [])

        if not dates and not times:
            session.pending_action = "reminder"
            return ActionResult(
                needs_followup=True,
                followup_prompt="When would you like to be reminded? Please specify a date or time.",
            )

        when = f"{dates[0] if dates else ''} {times[0] if times else ''}".strip()
        self.storage.save_note(f"REMINDER @ {when}: {text}")
        return ActionResult(handled=True, pre_response=f"⏰ Reminder set for **{when}**.")

    def _handle_search(self, text: str, entities: Dict, session) -> ActionResult:
        query = re.sub(
            r'\b(search|find|look\s+up|lookup)\s*(for)?\b', '', text, flags=re.IGNORECASE
        ).strip()
        results = self.storage.search_history(query)
        if not results:
            return ActionResult(handled=False, data={"search_query": query})
        return ActionResult(
            handled=True,
            pre_response=f"🔍 Found **{len(results)}** result(s) for '{query}' in your history.",
            data={"results": results[:5]},
        )

    def _handle_analytics(self, text: str, entities: Dict, session) -> ActionResult:
        stats = self.storage.get_analytics()
        if not stats:
            return ActionResult(handled=True, pre_response="📊 No analytics yet — start chatting!")
        top = ", ".join(f"{k}({v})" for k, v in stats.get("top_intents", []))
        return ActionResult(
            handled=True,
            pre_response=(
                f"📊 **Analytics:**\n"
                f"  • Total interactions: {stats['total_interactions']}\n"
                f"  • Top intents: {top}\n"
                f"  • Avg response time: {stats['avg_response_time_ms']} ms"
            ),
        )

    def _handle_qa(self, text: str, entities: Dict, session) -> ActionResult:
        return ActionResult(handled=False)

    def _handle_unknown(self, text: str, entities: Dict, session) -> ActionResult:
        return ActionResult(handled=False)

    # ------------------------------------------------------------------
    # Multi-turn resolution
    # ------------------------------------------------------------------

    def _resolve_pending(self, session, text: str, entities: Dict[str, List[str]]) -> ActionResult:
        """Resolve a pending multi-turn flow. entities is already the flat dict."""
        action = session.pending_action
        session.reset_pending()

        if action == "save_note":
            self.storage.save_note(text)
            return ActionResult(handled=True, pre_response=f"✅ Note saved: **\"{text}\"**")

        if action == "reminder":
            dates = entities.get("date_iso", []) + entities.get("date_natural", [])
            times = entities.get("time", [])
            when = f"{dates[0] if dates else ''} {times[0] if times else text}".strip()
            self.storage.save_note(f"REMINDER @ {when}: {text}")
            return ActionResult(handled=True, pre_response=f"⏰ Reminder set for **{when}**.")

        return ActionResult(handled=False)

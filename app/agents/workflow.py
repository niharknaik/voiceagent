"""
WorkflowManager — central orchestrator.

Fixes applied:
  - ActionExecutor injected via DI, not constructed internally (Bug #8)
  - Passes flat entities dict to ActionExecutor.execute() (Bug #4)
  - Entities shape now consistent throughout the pipeline
"""
import json
import time
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

from app.ai.base import BaseLLMProvider
from app.agents.actions import ActionExecutor
from app.intents.router import IntentRouter
from app.memory.conversation import ConversationMemory
from app.memory.session import Session
from app.regex_engine.processor import RegexProcessor
from app.storage.handler import StorageHandler
from app.storage.models import ConversationRecord
from app.utils.logger import app_logger


@dataclass
class ProcessResult:
    """Structured output of one agent turn."""
    user_input:       str
    cleaned_text:     str
    detected_intent:  str
    confidence:       float
    intent_method:    str
    entities:         Dict[str, Any]
    ai_response:      str
    response_time_ms: float
    needs_followup:   bool            = False
    followup_prompt:  str             = ""
    session_id:       str             = ""
    action_data:      Dict[str, Any]  = field(default_factory=dict)


class WorkflowManager:
    """Orchestrates the full 8-step agent pipeline."""

    SYSTEM_INSTRUCTION = (
        "You are a Voice AI Assistant. "
        "Answer clearly, helpfully, and concisely. "
        "You may use Markdown formatting for lists and emphasis."
    )

    def __init__(
        self,
        llm:     BaseLLMProvider,
        router:  IntentRouter,
        regex:   RegexProcessor,
        memory:  ConversationMemory,
        storage: StorageHandler,
        actions: ActionExecutor,          # Fix #8 — injected, not constructed here
    ) -> None:
        self.llm     = llm
        self.router  = router
        self.regex   = regex
        self.memory  = memory
        self.storage = storage
        self.actions = actions

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def process(self, text: str, session: Session) -> ProcessResult:
        """
        Run the full agent pipeline for one user turn.

        Pipeline:
          1. Clean & sanitise text
          2. Extract entities  (flat dict)
          3. Detect intent signals
          4. Classify intent
          5. Execute action / conditional flow
          6. Generate LLM response (if not pre-handled)
          7. Update memory
          8. Persist record
        """
        start = time.perf_counter()

        # Step 1 – Clean
        cleaned = self.regex.clean_text(text)

        # Step 2 – Extract entities → normalised to flat dict immediately
        entity_result = self.regex.extract_entities(cleaned)
        flat_entities: Dict[str, Any] = entity_result.get("entities", {})

        # Step 3 – Intent signals
        signals = self.regex.get_intent_signals(cleaned)

        # Step 4 – Classify intent
        intent_result = self.router.classify(cleaned, signals)
        app_logger.info(f"[Workflow] {intent_result}")

        # Step 5 – Execute action (passes flat entities — Fix #4)
        action = self.actions.execute(intent_result, cleaned, flat_entities, session)

        # Step 6 – Generate LLM response if action didn't handle it
        if action.pre_response:
            ai_response = action.pre_response
        elif action.needs_followup:
            ai_response = action.followup_prompt
        else:
            context = self.memory.get_context_string()
            ai_response = self.llm.generate_response(
                prompt=cleaned,
                system_instruction=self.SYSTEM_INSTRUCTION,
                context=context or None,
            )

        elapsed_ms = (time.perf_counter() - start) * 1000

        # Step 7 – Update memory
        self.memory.add_user(cleaned)
        self.memory.add_assistant(ai_response)

        # Step 8 – Persist
        record = ConversationRecord(
            user_input=text,
            cleaned_text=cleaned,
            detected_intent=intent_result.intent.value,
            extracted_entities=json.dumps(flat_entities),
            ai_response=ai_response,
            session_id=session.session_id,
            response_time_ms=round(elapsed_ms, 2),
            confidence=round(intent_result.confidence, 2),
        )
        self.storage.save_conversation(record)

        return ProcessResult(
            user_input=text,
            cleaned_text=cleaned,
            detected_intent=intent_result.intent.value,
            confidence=intent_result.confidence,
            intent_method=intent_result.method,
            entities=flat_entities,
            ai_response=ai_response,
            response_time_ms=round(elapsed_ms, 2),
            needs_followup=action.needs_followup,
            followup_prompt=action.followup_prompt,
            session_id=session.session_id,
            action_data=action.data,
        )

"""
Unit tests for IntentRouter — covers all three classification stages.
"""
import pytest
from unittest.mock import MagicMock

from app.intents.models import Intent
from app.intents.router import IntentRouter


@pytest.fixture
def router_no_llm():
    return IntentRouter(llm_provider=None)


class TestRuleBasedClassification:

    def test_greeting_signal(self, router_no_llm):
        result = router_no_llm.classify("Hello there!", ["greeting"])
        assert result.intent == Intent.GREETING
        assert result.method == "rule_based"
        assert result.confidence >= 0.9

    def test_farewell_signal(self, router_no_llm):
        result = router_no_llm.classify("Goodbye!", ["farewell"])
        assert result.intent == Intent.FAREWELL
        assert result.method == "rule_based"

    def test_save_note_signal(self, router_no_llm):
        result = router_no_llm.classify("Save this note", ["save_note_command"])
        assert result.intent == Intent.SAVE_NOTE

    def test_task_signal(self, router_no_llm):
        result = router_no_llm.classify("Show my tasks", ["task_command"])
        assert result.intent == Intent.SHOW_TASKS

    def test_summarize_signal(self, router_no_llm):
        result = router_no_llm.classify("Summarize this", ["summarize_command"])
        assert result.intent == Intent.SUMMARIZE

    def test_reminder_signal(self, router_no_llm):
        result = router_no_llm.classify("Remind me tomorrow", ["reminder_command"])
        assert result.intent == Intent.REMINDER

    def test_first_signal_wins(self, router_no_llm):
        # greeting comes before farewell in _SIGNAL_MAP iteration
        result = router_no_llm.classify("Hello bye", ["greeting", "farewell"])
        assert result.intent == Intent.GREETING


class TestKeywordFallback:

    def test_analytics_keyword(self, router_no_llm):
        result = router_no_llm.classify("Show me analytics", [])
        assert result.intent == Intent.ANALYTICS

    def test_statistics_keyword(self, router_no_llm):
        result = router_no_llm.classify("Give me statistics", [])
        assert result.intent == Intent.ANALYTICS

    def test_search_keyword(self, router_no_llm):
        result = router_no_llm.classify("Find something for me", [])
        assert result.intent == Intent.SEARCH

    def test_summarize_keyword(self, router_no_llm):
        result = router_no_llm.classify("summarize our conversation", [])
        assert result.intent == Intent.SUMMARIZE


class TestLLMFallback:

    def test_llm_called_when_no_signals_or_keywords(self):
        llm = MagicMock()
        llm.generate_response.return_value = "question_answering"
        router = IntentRouter(llm_provider=llm)
        result = router.classify("What is the meaning of life?", [])
        assert result.intent == Intent.QUESTION_ANSWER
        assert result.method == "llm"
        llm.generate_response.assert_called_once()

    def test_fallback_to_question_answer_on_llm_failure(self):
        llm = MagicMock()
        llm.generate_response.side_effect = RuntimeError("API down")
        router = IntentRouter(llm_provider=llm)
        result = router.classify("Something completely ambiguous xyz", [])
        assert result.intent == Intent.QUESTION_ANSWER
        assert result.method == "fallback"

    def test_llm_not_called_when_signal_matches(self):
        llm = MagicMock()
        router = IntentRouter(llm_provider=llm)
        router.classify("Hello!", ["greeting"])
        llm.generate_response.assert_not_called()

    def test_llm_not_called_when_keyword_matches(self):
        llm = MagicMock()
        router = IntentRouter(llm_provider=llm)
        router.classify("show analytics", [])
        llm.generate_response.assert_not_called()


class TestIntentResultShape:

    def test_result_has_confidence(self, router_no_llm):
        result = router_no_llm.classify("hello", ["greeting"])
        assert 0.0 <= result.confidence <= 1.0

    def test_result_has_signals(self, router_no_llm):
        result = router_no_llm.classify("hello", ["greeting"])
        assert "greeting" in result.signals

    def test_result_str(self, router_no_llm):
        result = router_no_llm.classify("hello", ["greeting"])
        assert "Intent=" in str(result)

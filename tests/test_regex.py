"""
Unit tests for RegexProcessor — covers all patterns required by prob.md.
"""
import pytest
from app.regex_engine.processor import RegexProcessor


@pytest.fixture
def proc():
    return RegexProcessor()


class TestEntityExtraction:

    def test_email_extraction(self, proc):
        result = proc.extract_entities("Email me at user@example.com")
        assert "email" in result["entities"]
        assert "user@example.com" in result["entities"]["email"]

    def test_phone_extraction(self, proc):
        result = proc.extract_entities("Call me at 123-456-7890")
        assert "phone" in result["entities"]

    def test_date_iso_extraction(self, proc):
        result = proc.extract_entities("Meeting on 2024-05-16")
        assert "date_iso" in result["entities"]
        assert "2024-05-16" in result["entities"]["date_iso"]

    def test_url_extraction(self, proc):
        result = proc.extract_entities("Visit https://google.com for more info")
        assert "url" in result["entities"]

    def test_greeting_signal(self, proc):
        signals = proc.get_intent_signals("Hello there!")
        assert "greeting" in signals

    def test_farewell_signal(self, proc):
        signals = proc.get_intent_signals("Goodbye, see you later")
        assert "farewell" in signals

    def test_save_note_signal(self, proc):
        signals = proc.get_intent_signals("Save this note for me")
        assert "save_note_command" in signals

    def test_task_command_signal(self, proc):
        signals = proc.get_intent_signals("Show my tasks")
        assert "task_command" in signals

    def test_summarize_signal(self, proc):
        signals = proc.get_intent_signals("Can you summarize this?")
        assert "summarize_command" in signals

    def test_priority_keyword(self, proc):
        result = proc.extract_entities("This is urgent and critical")
        assert "priority_keyword" in result["entities"]


class TestValidation:

    def test_valid_email(self, proc):
        assert proc.validate_email("test@example.com") is True

    def test_invalid_email(self, proc):
        assert proc.validate_email("not-an-email") is False

    def test_valid_phone(self, proc):
        assert proc.validate_phone("1234567890") is True

    def test_invalid_phone_short(self, proc):
        assert proc.validate_phone("12345") is False


class TestTextCleaning:

    def test_strips_extra_spaces(self, proc):
        assert proc.clean_text("  hello   world  ") == "hello world"

    def test_collapses_newlines(self, proc):
        assert proc.clean_text("hello\n\nworld") == "hello world"


class TestConfidenceScoring:

    def test_confidence_populated(self, proc):
        result = proc.extract_entities("user@example.com another@test.org")
        assert "email" in result["confidence"]
        assert result["confidence"]["email"] == 1.0  # 2 * 0.5, capped at 1.0

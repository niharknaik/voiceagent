"""
Unit tests for StorageHandler — CSV persistence, search, analytics, notes.
Uses tmp_path to isolate each test from the real data directory.
"""
import pytest
from unittest.mock import patch, PropertyMock

from app.storage.handler import StorageHandler
from app.storage.models import ConversationRecord


# ---------------------------------------------------------------------------
# Fixture — isolated StorageHandler backed by pytest's tmp_path
# ---------------------------------------------------------------------------

@pytest.fixture
def storage(tmp_path):
    """Patch settings paths to point at a temp directory."""
    with patch("app.storage.handler.settings") as mock_cfg:
        mock_cfg.DATA_DIR      = tmp_path
        mock_cfg.CSV_FILENAME  = "conversations.csv"
        mock_cfg.XLSX_FILENAME = "conversations.xlsx"
        yield StorageHandler()


def _make_record(**overrides) -> ConversationRecord:
    defaults = dict(
        user_input="Hello",
        cleaned_text="hello",
        detected_intent="greeting",
        extracted_entities="{}",
        ai_response="Hi there!",
        session_id="test-session",
        response_time_ms=42.0,
        confidence=0.92,
    )
    defaults.update(overrides)
    return ConversationRecord(**defaults)


# ---------------------------------------------------------------------------
# Save & retrieve
# ---------------------------------------------------------------------------

class TestSaveAndRetrieve:

    def test_save_creates_csv(self, storage):
        storage.save_conversation(_make_record())
        assert storage.csv_path.exists()

    def test_get_history_empty_before_any_save(self, storage):
        assert storage.get_history().empty

    def test_saves_single_row(self, storage):
        storage.save_conversation(_make_record())
        df = storage.get_history()
        assert len(df) == 1

    def test_saves_multiple_rows(self, storage):
        for i in range(5):
            storage.save_conversation(_make_record(user_input=f"message {i}"))
        df = storage.get_history()
        assert len(df) == 5

    def test_record_columns_present(self, storage):
        storage.save_conversation(_make_record())
        df = storage.get_history()
        for col in ("user_input", "ai_response", "detected_intent", "timestamp"):
            assert col in df.columns


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

class TestSearch:

    def test_finds_match_in_user_input(self, storage):
        storage.save_conversation(_make_record(user_input="tell me about Python"))
        assert len(storage.search_history("python")) == 1

    def test_finds_match_in_ai_response(self, storage):
        storage.save_conversation(_make_record(ai_response="Python is a great language"))
        assert len(storage.search_history("great language")) == 1

    def test_case_insensitive_search(self, storage):
        storage.save_conversation(_make_record(user_input="HELLO WORLD"))
        assert len(storage.search_history("hello world")) == 1

    def test_no_match_returns_empty(self, storage):
        storage.save_conversation(_make_record(user_input="hello"))
        assert storage.search_history("xyz_not_found_xyz") == []

    def test_empty_query_returns_empty(self, storage):
        storage.save_conversation(_make_record())
        assert storage.search_history("") == []


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------

class TestAnalytics:

    def test_empty_returns_empty_dict(self, storage):
        assert storage.get_analytics() == {}

    def test_counts_total_interactions(self, storage):
        for _ in range(3):
            storage.save_conversation(_make_record())
        stats = storage.get_analytics()
        assert stats["total_interactions"] == 3

    def test_intent_distribution_populated(self, storage):
        storage.save_conversation(_make_record(detected_intent="greeting"))
        storage.save_conversation(_make_record(detected_intent="question_answering"))
        stats = storage.get_analytics()
        assert "greeting" in stats["intent_distribution"]
        assert "question_answering" in stats["intent_distribution"]

    def test_avg_response_time(self, storage):
        storage.save_conversation(_make_record(response_time_ms=100.0))
        storage.save_conversation(_make_record(response_time_ms=200.0))
        stats = storage.get_analytics()
        assert stats["avg_response_time_ms"] == 150.0


# ---------------------------------------------------------------------------
# Notes / Tasks
# ---------------------------------------------------------------------------

class TestNotes:

    def test_save_and_retrieve_note(self, storage):
        storage.save_note("Buy groceries")
        assert "Buy groceries" in storage.get_tasks()

    def test_multiple_notes(self, storage):
        storage.save_note("Task one")
        storage.save_note("Task two")
        tasks = storage.get_tasks()
        assert len(tasks) == 2

    def test_newlines_sanitised(self, storage):
        storage.save_note("line1\nline2\r\nline3")
        tasks = storage.get_tasks()
        assert any("\n" not in t for t in tasks)

    def test_get_tasks_empty_before_any_note(self, storage):
        assert storage.get_tasks() == []


# ---------------------------------------------------------------------------
# Sorting & filtering
# ---------------------------------------------------------------------------

class TestSortAndFilter:

    def test_sort_by_response_time(self, storage):
        storage.save_conversation(_make_record(response_time_ms=300.0))
        storage.save_conversation(_make_record(response_time_ms=50.0))
        sorted_df = storage.sort_history(by="response_time_ms", ascending=True)
        times = sorted_df["response_time_ms"].tolist()
        assert times == sorted(times)

    def test_filter_by_intent(self, storage):
        storage.save_conversation(_make_record(detected_intent="greeting"))
        storage.save_conversation(_make_record(detected_intent="search"))
        results = storage.filter_by_intent("greeting")
        assert all(r["detected_intent"] == "greeting" for r in results)

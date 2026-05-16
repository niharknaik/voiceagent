"""
StorageHandler — CSV/XLSX persistence with analytics.

Fixes applied:
  - XLSX no longer written on every save (was O(n²)) — Bug #2
    Now generated on-demand via generate_xlsx()
  - search_history() uses pandas str.contains() instead of df.apply() — Bug #3
  - Input sanitisation for notes content — Bug #14
"""
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from app.config.config import settings
from app.storage.models import ConversationRecord
from app.utils.logger import app_logger


class StorageHandler:
    """Read/write operations for conversations and notes."""

    NOTES_FILENAME = "notes.csv"

    def __init__(self) -> None:
        self.csv_path   = settings.DATA_DIR / settings.CSV_FILENAME
        self.notes_path = settings.DATA_DIR / self.NOTES_FILENAME

    # ------------------------------------------------------------------
    # Conversation persistence (CSV only — XLSX on demand)
    # ------------------------------------------------------------------

    def save_conversation(self, record: ConversationRecord) -> None:
        """
        Append one record to CSV.
        XLSX is NOT written here — use generate_xlsx() when a download is needed.
        Fix #2: eliminates the O(n²) read-entire-file-on-every-write pattern.
        """
        row = pd.DataFrame([record.to_dict()])
        try:
            header = not self.csv_path.exists()
            row.to_csv(self.csv_path, mode="a", header=header, index=False)
            app_logger.info(f"[Storage] Saved row to {self.csv_path.name}")
        except Exception as exc:
            app_logger.error(f"[Storage] CSV write failed: {exc}")

    def generate_xlsx(self) -> Optional[str]:
        """
        Generate (or regenerate) the XLSX from the current CSV.
        Call this only when needed (e.g., the user clicks 'Download XLSX').
        Returns the path to the file, or None on failure.
        """
        xlsx_path = settings.DATA_DIR / settings.XLSX_FILENAME
        df = self.get_history()
        if df.empty:
            return None
        try:
            df.to_excel(xlsx_path, index=False)
            app_logger.info(f"[Storage] XLSX generated: {xlsx_path}")
            return str(xlsx_path)
        except Exception as exc:
            app_logger.error(f"[Storage] XLSX generation failed: {exc}")
            return None

    # ------------------------------------------------------------------
    # Notes / Tasks
    # ------------------------------------------------------------------

    def save_note(self, content: str) -> None:
        """Append a note to notes.csv. Sanitises content — Fix #14."""
        # Remove characters that could break CSV structure
        safe_content = content.replace("\n", " ").replace("\r", " ").strip()
        df = pd.DataFrame([{
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": safe_content,
        }])
        header = not self.notes_path.exists()
        try:
            df.to_csv(self.notes_path, mode="a", header=header, index=False)
            app_logger.info(f"[Storage] Note saved: {safe_content[:60]}")
        except Exception as exc:
            app_logger.error(f"[Storage] Note save failed: {exc}")

    def get_tasks(self) -> List[str]:
        if not self.notes_path.exists():
            return []
        try:
            df = pd.read_csv(self.notes_path)
            return df["note"].dropna().tolist()
        except Exception as exc:
            app_logger.error(f"[Storage] get_tasks failed: {exc}")
            return []

    # ------------------------------------------------------------------
    # Query / Retrieval
    # ------------------------------------------------------------------

    def get_history(self) -> pd.DataFrame:
        """Load full conversation history as a DataFrame."""
        if not self.csv_path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(self.csv_path)
        except Exception as exc:
            app_logger.error(f"[Storage] get_history failed: {exc}")
            return pd.DataFrame()

    def search_history(self, query: str) -> List[Dict]:
        """
        Full-text search using pandas str.contains() — vectorised.
        Fix #3: replaces slow df.apply(lambda ..., axis=1).
        """
        df = self.get_history()
        if df.empty or not query:
            return []
        q = query.lower()
        mask = (
            df["user_input"].str.contains(q, case=False, na=False)
            | df["ai_response"].str.contains(q, case=False, na=False)
        )
        return df[mask].to_dict(orient="records")

    def filter_by_intent(self, intent: str) -> List[Dict]:
        """Filter rows by a specific intent using filter()."""
        df = self.get_history()
        if df.empty:
            return []
        return list(filter(
            lambda r: r.get("detected_intent") == intent,
            df.to_dict("records"),
        ))

    def sort_history(self, by: str = "timestamp", ascending: bool = False) -> pd.DataFrame:
        """Sort history by any column."""
        df = self.get_history()
        if df.empty or by not in df.columns:
            return df
        return df.sort_values(by=by, ascending=ascending)

    # ------------------------------------------------------------------
    # Analytics (Counter, defaultdict, sorted)
    # ------------------------------------------------------------------

    def get_analytics(self) -> Dict[str, Any]:
        df = self.get_history()
        if df.empty:
            return {}

        records = df.to_dict("records")
        intent_counter  = Counter(r.get("detected_intent", "unknown") for r in records)
        by_date: Dict[str, List] = defaultdict(list)
        for r in records:
            day = str(r.get("timestamp", ""))[:10]
            by_date[day].append(r)

        top_intents = sorted(intent_counter.items(), key=lambda x: x[1], reverse=True)[:3]
        times = [r.get("response_time_ms", 0) for r in records if r.get("response_time_ms")]
        avg_time = sum(times) / len(times) if times else 0.0

        return {
            "total_interactions":   len(records),
            "intent_distribution":  dict(intent_counter),
            "top_intents":          top_intents,
            "interactions_by_date": {k: len(v) for k, v in by_date.items()},
            "avg_response_time_ms": round(avg_time, 2),
        }

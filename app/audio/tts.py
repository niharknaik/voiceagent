"""
GoogleTTS — Text-to-Speech with gTTS primary and pyttsx3 offline fallback.

Features:
  - gTTS (cloud) as primary — natural sounding voice
  - pyttsx3 (offline) as fallback — works without internet
  - Content-hash file cache — identical responses never re-generated
  - Saves audio to data/audio_responses/
  - Graceful failure — UI receives None and skips audio without crashing
"""
import hashlib
import re
from pathlib import Path
from typing import Optional

from gtts import gTTS

from app.config.config import settings
from app.utils.logger import app_logger

# Markdown stripping rules applied once at import time
_MD_RULES = [
    (re.compile(r'\*{1,2}(.+?)\*{1,2}'), r'\1'),   # bold / italic
    (re.compile(r'#{1,6}\s*'), ''),                  # headings
    (re.compile(r'`{1,3}(.+?)`{1,3}'), r'\1'),      # inline / block code
    (re.compile(r'\[(.+?)\]\(.+?\)'), r'\1'),        # hyperlinks
]


class GoogleTTS:
    """TTS with gTTS primary and pyttsx3 offline fallback."""

    def __init__(self):
        self.lang        = settings.TTS_LANGUAGE
        self.output_dir  = settings.DATA_DIR / "audio_responses"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._pyttsx3_engine = None   # lazy-loaded on first fallback use

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_speech(self, text: str) -> Optional[str]:
        """
        Convert text to an audio file.

        Tries gTTS (MP3, cloud) first; falls back to pyttsx3 (WAV, offline).
        Uses a content-hash as the filename so identical responses are cached.

        Returns:
            Absolute path to the audio file, or None on failure.
        """
        if not text or not text.strip():
            app_logger.warning("[TTS] Empty text — skipping.")
            return None

        clean_text = self._strip_markdown(text)

        # Check cache for either format before generating
        mp3_path = self.output_dir / self._hash_filename(clean_text, ".mp3")
        wav_path = self.output_dir / self._hash_filename(clean_text, ".wav")
        for cached in (mp3_path, wav_path):
            if cached.exists():
                app_logger.debug(f"[TTS] Cache hit: {cached.name}")
                return str(cached)

        return self._gtts_generate(clean_text, mp3_path) or self._pyttsx3_generate(clean_text, wav_path)

    # ------------------------------------------------------------------
    # Private — generation backends
    # ------------------------------------------------------------------

    def _gtts_generate(self, text: str, output_path: Path) -> Optional[str]:
        try:
            tts = gTTS(text=text, lang=self.lang, slow=False)
            tts.save(str(output_path))
            app_logger.info(f"[TTS] gTTS saved: {output_path.name}")
            return str(output_path)
        except Exception as exc:
            app_logger.warning(f"[TTS] gTTS failed, trying offline fallback: {exc}")
            return None

    def _pyttsx3_generate(self, text: str, output_path: Path) -> Optional[str]:
        try:
            import pyttsx3
            if self._pyttsx3_engine is None:
                self._pyttsx3_engine = pyttsx3.init()
                self._pyttsx3_engine.setProperty("rate", 175)
            self._pyttsx3_engine.save_to_file(text, str(output_path))
            self._pyttsx3_engine.runAndWait()
            if output_path.exists():
                app_logger.info(f"[TTS] pyttsx3 saved: {output_path.name}")
                return str(output_path)
        except Exception as exc:
            app_logger.error(f"[TTS] pyttsx3 fallback failed: {exc}")
        return None

    # ------------------------------------------------------------------
    # Private — helpers
    # ------------------------------------------------------------------

    def _hash_filename(self, text: str, ext: str = ".mp3") -> str:
        h = hashlib.md5(text.encode()).hexdigest()[:12]
        return f"response_{h}{ext}"

    def _strip_markdown(self, text: str) -> str:
        for pattern, replacement in _MD_RULES:
            text = pattern.sub(replacement, text)
        return text.strip()

"""
WhisperSTT — Speech-to-Text using OpenAI Whisper.

Features:
  - WAV files decoded with stdlib wave + numpy — zero ffmpeg dependency
    for the primary mic-recording path
  - imageio-ffmpeg bundle auto-configured as 'ffmpeg.exe' for other formats
  - Thread-safe singleton model loading (double-checked locking)
  - Returns (transcript, error_msg) tuple so the UI shows real failure reasons
"""
import os
import threading
import wave
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# ── Bundle ffmpeg for non-WAV formats ──────────────────────────────────────
# imageio-ffmpeg ships a static binary named ffmpeg-win-x86_64-vX.Y.exe.
# Whisper calls plain 'ffmpeg', so we copy it under that name once.
try:
    import imageio_ffmpeg as _iff
    _ffmpeg_src = _iff.get_ffmpeg_exe()
    _ffmpeg_dir = os.path.dirname(_ffmpeg_src)
    _ffmpeg_dst = os.path.join(_ffmpeg_dir, "ffmpeg.exe")
    if not os.path.exists(_ffmpeg_dst) and os.path.exists(_ffmpeg_src):
        import shutil as _sh
        _sh.copy2(_ffmpeg_src, _ffmpeg_dst)
    if _ffmpeg_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
except Exception:
    pass  # system ffmpeg will be used if available

import whisper

from app.config.config import settings
from app.utils.logger import app_logger

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
_WHISPER_SR = 16_000


class WhisperSTT:
    """Thread-safe, lazy-loading Whisper model for speech transcription."""

    _model = None
    _lock  = threading.Lock()

    def __init__(self):
        self.model_size = settings.STT_MODEL

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def transcribe(self, audio_path: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Transcribe an audio file to text.

        Returns:
            (transcript, None)       on success
            (None, error_message)    on failure
        """
        path = Path(audio_path)

        if not path.exists():
            return None, f"Audio file not found: {audio_path}"

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return None, f"Unsupported format '{path.suffix}'. Supported: {SUPPORTED_EXTENSIONS}"

        if path.stat().st_size == 0:
            return None, "Audio recording is empty — no audio was captured."

        try:
            model = self._get_model()

            if path.suffix.lower() == ".wav":
                # Decode WAV natively — no ffmpeg needed
                audio_arr = self._load_wav(path)
                result = model.transcribe(audio_arr, fp16=False)
            else:
                # Other formats use ffmpeg (bundled via imageio-ffmpeg above)
                result = model.transcribe(str(path), fp16=False)

            transcript = result.get("text", "").strip()
            if not transcript:
                return None, "No speech detected. Please speak clearly and try again."

            app_logger.info(f"[STT] Transcribed: {transcript[:80]}...")
            return transcript, None

        except Exception as exc:
            app_logger.error(f"[STT] Transcription failed: {exc}")
            return None, f"Transcription failed: {exc}"

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _load_wav(self, path: Path) -> np.ndarray:
        """Read a WAV file and return a float32 mono array at 16 000 Hz."""
        with wave.open(str(path), "rb") as wf:
            n_ch     = wf.getnchannels()
            sw       = wf.getsampwidth()
            rate     = wf.getframerate()
            raw      = wf.readframes(wf.getnframes())

        # bytes → float32
        if sw == 2:
            audio = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            audio = np.frombuffer(raw, np.int32).astype(np.float32) / 2_147_483_648.0
        else:
            audio = np.frombuffer(raw, np.uint8).astype(np.float32) / 128.0 - 1.0

        # multi-channel → mono
        if n_ch > 1:
            audio = audio.reshape(-1, n_ch).mean(axis=1)

        # resample to 16 000 Hz if needed
        if rate != _WHISPER_SR:
            n = int(len(audio) * _WHISPER_SR / rate)
            audio = np.interp(np.linspace(0, len(audio) - 1, n),
                              np.arange(len(audio)), audio)

        return audio.astype(np.float32)

    def _get_model(self):
        if WhisperSTT._model is None:
            with WhisperSTT._lock:
                if WhisperSTT._model is None:
                    app_logger.info(f"[STT] Loading Whisper '{self.model_size}' model...")
                    WhisperSTT._model = whisper.load_model(self.model_size)
                    app_logger.info("[STT] Whisper model loaded.")
        return WhisperSTT._model

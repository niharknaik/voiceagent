"""
Application settings — single source of truth.

Features:
  - Single Settings() instantiation
  - SecretStr for GEMINI_API_KEY (keeps key out of logs)
  - Paths as @property (not pydantic fields) — immune to packaging issues
  - Auto-discovers ffmpeg on Windows even if PATH wasn't refreshed
"""
import glob
import os
import shutil
from pathlib import Path
from typing import Optional

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def _ensure_ffmpeg_on_path() -> None:
    """
    On Windows, winget/choco/scoop install ffmpeg but the current process
    may have been started before the PATH was updated. This function
    searches common install locations and injects the bin/ directory into
    the running process's PATH so Whisper can find it.
    """
    # Already available — nothing to do
    if shutil.which("ffmpeg"):
        return

    # Refresh PATH from the registry (picks up changes made after this process started)
    machine_path = os.environ.get("PATH", "")
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment") as key:
            machine_path = winreg.QueryValueEx(key, "Path")[0]
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as key:
            user_path = winreg.QueryValueEx(key, "Path")[0]
        os.environ["PATH"] = machine_path + ";" + user_path
    except Exception:
        pass  # Not Windows or registry access failed — continue with fallback

    if shutil.which("ffmpeg"):
        return

    # Fallback: scan known install locations
    home = Path.home()
    candidates = [
        # winget (Gyan.FFmpeg)
        home / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages",
        # Chocolatey
        Path(r"C:\ProgramData\chocolatey\bin"),
        # Scoop
        home / "scoop" / "shims",
        # Manual install
        Path(r"C:\ffmpeg\bin"),
    ]

    for base in candidates:
        if not base.exists():
            continue
        # winget nests under a versioned folder
        for match in glob.glob(str(base / "**" / "ffmpeg.exe"), recursive=True):
            ffmpeg_dir = str(Path(match).parent)
            os.environ["PATH"] = ffmpeg_dir + ";" + os.environ.get("PATH", "")
            return


class Settings(BaseSettings):
    # ── Application ──────────────────────────────────────────────────────
    APP_NAME: str = "Voice Agentic AI Assistant"
    DEBUG: bool = False

    # ── Secrets (SecretStr keeps values out of logs/repr) ─────────────────
    GEMINI_API_KEY: Optional[SecretStr] = None

    # ── Audio ─────────────────────────────────────────────────────────────
    STT_MODEL: str = "base"       # whisper: tiny | base | small | medium | large
    TTS_LANGUAGE: str = "en"

    # ── Memory ────────────────────────────────────────────────────────────
    MEMORY_MAX_TURNS: int = 10

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Derived paths (properties, not pydantic fields) ───────────────────
    @property
    def BASE_DIR(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def DATA_DIR(self) -> Path:
        return self.BASE_DIR / "data"

    @property
    def LOG_DIR(self) -> Path:
        return self.BASE_DIR / "logs"

    @property
    def CSV_FILENAME(self) -> str:
        return "conversations.csv"

    @property
    def XLSX_FILENAME(self) -> str:
        return "conversations.xlsx"

    # ── Safe accessor ─────────────────────────────────────────────────────
    def get_api_key(self) -> str:
        """Return the raw API key. Raises if unset."""
        if self.GEMINI_API_KEY is None:
            raise ValueError(
                "GEMINI_API_KEY is not set. "
                "Create a .env file and add: GEMINI_API_KEY=your_key_here"
            )
        return self.GEMINI_API_KEY.get_secret_value()

    def setup_directories(self) -> None:
        """Ensure required directories exist. Called once at startup."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.LOG_DIR.mkdir(parents=True, exist_ok=True)


# ── Singleton ─────────────────────────────────────────────────────────────
_ensure_ffmpeg_on_path()          # Fix PATH before anything else runs
settings = Settings()
settings.setup_directories()

import sys
from loguru import logger
from app.config.config import settings


def setup_logger():
    """Configure loguru with rotating file handler and console output."""
    logger.remove()

    # ── Console ──────────────────────────────────────────────────────────
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> "
            "- <level>{message}</level>"
        ),
        level="DEBUG" if settings.DEBUG else "INFO",
    )

    # ── Rotating file ─────────────────────────────────────────────────────
    # Ensure LOG_DIR exists BEFORE calling logger.add() (was missing before)
    settings.LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = settings.LOG_DIR / "app.log"

    logger.add(
        log_file,
        rotation="10 MB",
        retention="1 week",
        compression="zip",
        level="DEBUG",
        # Never log the full Settings repr (would expose SecretStr context)
        filter=lambda record: "GEMINI_API_KEY" not in record["message"],
    )

    return logger


app_logger = setup_logger()

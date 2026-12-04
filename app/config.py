"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    sarvam_api_key: str = os.getenv("SARVAM_API_KEY", "")
    sarvam_base_url: str = os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai")
    sarvam_chat_model: str = os.getenv(
        "SARVAM_CHAT_MODEL",
        os.getenv("SARVAM_LLM_MODEL", "sarvam-105b-conversations"),
    )
    sarvam_llm_model: str = sarvam_chat_model
    sarvam_tts_speaker: str = os.getenv("SARVAM_TTS_SPEAKER", "ritu")
    sarvam_tts_model: str = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
    sarvam_stt_model: str = os.getenv("SARVAM_STT_MODEL", "saarika:v2.5")
    timezone: str = os.getenv("TIMEZONE", "Asia/Kolkata")
    sqlite_db_path: str = os.getenv("SQLITE_DB_PATH", "data/callbacks.db")
    json_log_path: str = os.getenv("JSON_LOG_PATH", "data/callbacks.json")
    database_url: str | None = os.getenv("DATABASE_URL") or None
    webhook_secret: str | None = os.getenv("WEBHOOK_SECRET") or None
    google_sheets_webhook_url: str = os.getenv("GOOGLE_SHEETS_WEBHOOK_URL", "")


settings = Settings()

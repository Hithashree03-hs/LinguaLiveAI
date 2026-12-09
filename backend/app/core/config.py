import logging
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_ROOT_DIR = _BACKEND_DIR.parent
_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)
_PLACEHOLDER_PREFIXES = ("replace_with", "changeme", "your-", "secret-here")


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env files."""

    model_config = SettingsConfigDict(
        env_file=(str(_BACKEND_DIR / ".env"), str(_ROOT_DIR / ".env")),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "LinguaLive API"
    APP_ENV: str = "development"
    DEBUG: bool = False
    API_PREFIX: str = "/api"

    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/lingualive"

    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 10080  # 7 days

    WHISPER_MODEL_SIZE: str = "small"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"
    WHISPER_PRELOAD_ON_STARTUP: bool = True
    WHISPER_CACHE_DIR: str = str(_BACKEND_DIR / "models_cache")
    WHISPER_CPU_THREADS: int = 0

    STREAM_INFERENCE_INTERVAL_SEC: float = 1.6
    STREAM_MIN_AUDIO_SEC: float = 0.8
    STREAM_WINDOW_KEEP_SEC: float = 12.0
    STREAM_COMMIT_MARGIN_SEC: float = 2.0
    MAX_AUDIO_BUFFER_MB: int = 100

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                import json

                return [str(origin).strip().rstrip("/") for origin in json.loads(stripped)]
            return [origin.strip().rstrip("/") for origin in stripped.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip().rstrip("/") for origin in value if str(origin).strip()]
        return ["http://localhost:5173"]

    @model_validator(mode="after")
    def validate_security_settings(self) -> "Settings":
        env_lower = self.APP_ENV.lower().strip()
        secret = self.JWT_SECRET_KEY.strip()
        is_placeholder = not secret or any(
            secret.lower().startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES
        )
        if env_lower == "production" and (is_placeholder or len(secret) < 32):
            raise ValueError(
                "JWT_SECRET_KEY must be set to a secure random string (>= 32 chars) in production."
            )
        if is_placeholder:
            logger.warning(
                "JWT_SECRET_KEY is not configured; using an ephemeral secret for this %s process.",
                self.APP_ENV,
            )
            self.JWT_SECRET_KEY = _EPHEMERAL_DEV_SECRET
        return self

    @property
    def sqlalchemy_database_url(self) -> str:
        """Normalize Postgres connection URIs for SQLAlchemy + psycopg3."""
        url = self.DATABASE_URL.strip()
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


settings = get_settings()

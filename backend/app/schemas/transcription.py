from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TranscriptionCreateRequest(BaseModel):
    """Payload to create and save a new transcription."""

    title: str = Field(..., min_length=1, max_length=255)
    transcript: str = Field(..., min_length=1, max_length=200000)
    language: str = Field(..., min_length=1, max_length=64)
    duration: float = Field(default=0.0, ge=0.0, le=86400.0)
    client_request_id: str | None = Field(default=None, max_length=64)

    @field_validator("title", "language")
    @classmethod
    def strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace only.")
        return cleaned

    @field_validator("transcript")
    @classmethod
    def validate_transcript(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Transcript content cannot be empty.")
        return cleaned

    @field_validator("client_request_id")
    @classmethod
    def clean_request_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class TranscriptionUpdateRequest(BaseModel):
    """Payload to update an existing transcription."""

    title: str | None = Field(default=None, min_length=1, max_length=255)
    transcript: str | None = Field(default=None, min_length=1, max_length=200000)
    language: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("title", "transcript", "language")
    @classmethod
    def strip_non_empty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Updated value cannot be blank.")
        return cleaned


class TranscriptionResponse(BaseModel):
    """Serialized transcription record."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    title: str
    transcript: str
    language: str
    duration: float
    created_at: datetime
    updated_at: datetime


class TranscriptionListResponse(BaseModel):
    """Paginated transcription history response."""

    items: list[TranscriptionResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    available_languages: list[str]


class DailyActivityPoint(BaseModel):
    """Activity bucket for a single calendar date."""

    date: str
    count: int
    duration_seconds: float


class LanguageBreakdownItem(BaseModel):
    """Count of transcriptions per detected language."""

    language: str
    count: int


class TranscriptionStatsResponse(BaseModel):
    """Dashboard summary metrics scoped to the authenticated user."""

    total_transcriptions: int
    total_duration_seconds: float
    total_words: int
    transcriptions_last_7_days: int
    languages_breakdown: list[LanguageBreakdownItem]
    daily_activity: list[DailyActivityPoint]
    recent_transcriptions: list[TranscriptionResponse]

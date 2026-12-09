import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.transcription import Transcription
from app.schemas.transcription import (
    DailyActivityPoint,
    LanguageBreakdownItem,
    TranscriptionCreateRequest,
    TranscriptionListResponse,
    TranscriptionResponse,
    TranscriptionStatsResponse,
    TranscriptionUpdateRequest,
)


class TranscriptionNotFoundError(Exception):
    """Raised when a transcription does not exist or is not owned by the caller."""


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def create_transcription(
    db: Session,
    user_id: UUID,
    payload: TranscriptionCreateRequest,
) -> Transcription:
    """Create a transcription for user_id, with optional client_request_id idempotency."""
    if payload.client_request_id:
        existing = db.scalar(
            select(Transcription).where(
                Transcription.user_id == user_id,
                Transcription.client_request_id == payload.client_request_id,
            )
        )
        if existing is not None:
            return existing

    record = Transcription(
        user_id=user_id,
        title=payload.title,
        transcript=payload.transcript,
        language=payload.language.lower(),
        duration=round(float(payload.duration), 2),
        client_request_id=payload.client_request_id,
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        if payload.client_request_id:
            existing = db.scalar(
                select(Transcription).where(
                    Transcription.user_id == user_id,
                    Transcription.client_request_id == payload.client_request_id,
                )
            )
            if existing is not None:
                return existing
        raise
    db.refresh(record)
    return record


def get_user_transcription(
    db: Session,
    user_id: UUID,
    transcription_id: UUID,
) -> Transcription:
    """Fetch a single transcription strictly owned by user_id."""
    record = db.scalar(
        select(Transcription).where(
            Transcription.id == transcription_id,
            Transcription.user_id == user_id,
        )
    )
    if record is None:
        raise TranscriptionNotFoundError("Transcription not found.")
    return record


def list_transcriptions(
    db: Session,
    user_id: UUID,
    search: str | None = None,
    language: str | None = None,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    page: int = 1,
    page_size: int = 10,
) -> TranscriptionListResponse:
    """List user transcriptions with search, language filtering, sorting, and pagination."""
    filters = [Transcription.user_id == user_id]

    if search and search.strip():
        pattern = f"%{_escape_like(search.strip())}%"
        filters.append(
            or_(
                Transcription.title.ilike(pattern, escape="\\"),
                Transcription.transcript.ilike(pattern, escape="\\"),
            )
        )

    if language and language.strip() and language.strip().lower() != "all":
        filters.append(Transcription.language == language.strip().lower())

    sort_columns = {
        "created_at": Transcription.created_at,
        "updated_at": Transcription.updated_at,
        "duration": Transcription.duration,
        "title": Transcription.title,
    }
    order_col = sort_columns.get(sort_by, Transcription.created_at)
    order_expr = asc(order_col) if sort_order.lower() == "asc" else desc(order_col)

    total = db.scalar(select(func.count(Transcription.id)).where(*filters)) or 0
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    safe_page = min(max(1, page), total_pages)
    offset = (safe_page - 1) * page_size

    rows = db.scalars(
        select(Transcription)
        .where(*filters)
        .order_by(order_expr, desc(Transcription.id))
        .offset(offset)
        .limit(page_size)
    ).all()

    available_langs_raw = db.scalars(
        select(Transcription.language)
        .where(Transcription.user_id == user_id)
        .distinct()
        .order_by(Transcription.language.asc())
    ).all()

    return TranscriptionListResponse(
        items=[TranscriptionResponse.model_validate(row) for row in rows],
        total=int(total),
        page=safe_page,
        page_size=page_size,
        total_pages=total_pages,
        available_languages=list(available_langs_raw),
    )


def update_transcription(
    db: Session,
    user_id: UUID,
    transcription_id: UUID,
    payload: TranscriptionUpdateRequest,
) -> Transcription:
    """Update title, transcript, or language for a user-owned transcription."""
    record = get_user_transcription(db, user_id, transcription_id)

    if payload.title is not None:
        record.title = payload.title
    if payload.transcript is not None:
        record.transcript = payload.transcript
    if payload.language is not None:
        record.language = payload.language.lower()

    record.updated_at = datetime.now(timezone.utc)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def delete_transcription(
    db: Session,
    user_id: UUID,
    transcription_id: UUID,
) -> None:
    """Delete a transcription owned by user_id."""
    record = get_user_transcription(db, user_id, transcription_id)
    db.delete(record)
    db.commit()


def get_transcription_stats(db: Session, user_id: UUID) -> TranscriptionStatsResponse:
    """Compute dashboard summary statistics from the user's saved transcriptions."""
    rows = db.scalars(
        select(Transcription)
        .where(Transcription.user_id == user_id)
        .order_by(desc(Transcription.created_at))
    ).all()

    now = datetime.now(timezone.utc)
    seven_days_ago = now - timedelta(days=6)
    start_date = seven_days_ago.date()

    total_duration = 0.0
    total_words = 0
    last_7_count = 0
    lang_counter: Counter[str] = Counter()
    daily_counts: dict[str, int] = defaultdict(int)
    daily_durations: dict[str, float] = defaultdict(float)

    for row in rows:
        total_duration += float(row.duration or 0.0)
        total_words += len((row.transcript or "").split())
        lang_counter[row.language] += 1

        created = row.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        created_date = created.astimezone(timezone.utc).date()
        if created_date >= start_date:
            last_7_count += 1
            date_key = created_date.isoformat()
            daily_counts[date_key] += 1
            daily_durations[date_key] += float(row.duration or 0.0)

    daily_activity: list[DailyActivityPoint] = []
    for day_offset in range(7):
        day = (start_date + timedelta(days=day_offset)).isoformat()
        daily_activity.append(
            DailyActivityPoint(
                date=day,
                count=daily_counts[day],
                duration_seconds=round(daily_durations[day], 1),
            )
        )

    languages_breakdown = [
        LanguageBreakdownItem(language=lang, count=cnt)
        for lang, cnt in lang_counter.most_common()
    ]

    return TranscriptionStatsResponse(
        total_transcriptions=len(rows),
        total_duration_seconds=round(total_duration, 1),
        total_words=total_words,
        transcriptions_last_7_days=last_7_count,
        languages_breakdown=languages_breakdown,
        daily_activity=daily_activity,
        recent_transcriptions=[TranscriptionResponse.model_validate(r) for r in rows[:5]],
    )

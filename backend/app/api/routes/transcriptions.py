from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.database import get_db
from app.models.user import User
from app.schemas.transcription import (
    TranscriptionCreateRequest,
    TranscriptionListResponse,
    TranscriptionResponse,
    TranscriptionStatsResponse,
    TranscriptionUpdateRequest,
)
from app.services.transcription_service import (
    TranscriptionNotFoundError,
    create_transcription,
    delete_transcription,
    get_transcription_stats,
    get_user_transcription,
    list_transcriptions,
    update_transcription,
)

router = APIRouter(prefix="/transcriptions", tags=["Transcriptions"])


@router.get(
    "/stats",
    response_model=TranscriptionStatsResponse,
    status_code=status.HTTP_200_OK,
    summary="Get dashboard statistics for the authenticated user",
)
def get_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TranscriptionStatsResponse:
    return get_transcription_stats(db, current_user.id)


@router.get(
    "",
    response_model=TranscriptionListResponse,
    status_code=status.HTTP_200_OK,
    summary="List saved transcriptions with search, filtering, sorting, and pagination",
)
def get_transcriptions(
    search: str | None = Query(default=None, max_length=200),
    language: str | None = Query(default=None, max_length=64),
    sort_by: Literal["created_at", "updated_at", "duration", "title"] = Query(
        default="created_at"
    ),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TranscriptionListResponse:
    return list_transcriptions(
        db=db,
        user_id=current_user.id,
        search=search,
        language=language,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
    )


@router.post(
    "",
    response_model=TranscriptionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Save a new transcription",
)
def create_new_transcription(
    payload: TranscriptionCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TranscriptionResponse:
    record = create_transcription(db, current_user.id, payload)
    return TranscriptionResponse.model_validate(record)


@router.get(
    "/{transcription_id}",
    response_model=TranscriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a single transcription by ID",
)
def get_transcription_by_id(
    transcription_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TranscriptionResponse:
    try:
        record = get_user_transcription(db, current_user.id, transcription_id)
    except TranscriptionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return TranscriptionResponse.model_validate(record)


@router.put(
    "/{transcription_id}",
    response_model=TranscriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Update an existing transcription",
)
def update_transcription_by_id(
    transcription_id: UUID,
    payload: TranscriptionUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TranscriptionResponse:
    try:
        record = update_transcription(db, current_user.id, transcription_id, payload)
    except TranscriptionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return TranscriptionResponse.model_validate(record)


@router.delete(
    "/{transcription_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a transcription",
)
def delete_transcription_by_id(
    transcription_id: UUID,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    try:
        delete_transcription(db, current_user.id, transcription_id)
    except TranscriptionNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)

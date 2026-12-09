from datetime import datetime, timezone

from fastapi import APIRouter, Response, status

from app.core.config import settings
from app.core.database import check_database_health
from app.schemas.health import HealthResponse
from app.services.speech_service import speech_engine

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check(response: Response) -> HealthResponse:
    db_ok, db_error = check_database_health()
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        environment=settings.APP_ENV,
        database="connected" if db_ok else "unavailable",
        whisper_model=settings.WHISPER_MODEL_SIZE,
        whisper_loaded=speech_engine.is_loaded,
        timestamp=datetime.now(timezone.utc),
        detail=db_error if not db_ok else None,
    )

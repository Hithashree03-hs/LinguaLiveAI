from datetime import datetime
from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health check payload reporting API, database, and speech engine readiness."""

    status: Literal["ok", "degraded"]
    environment: str
    database: Literal["connected", "unavailable"]
    whisper_model: str
    whisper_loaded: bool
    timestamp: datetime
    detail: str | None = None

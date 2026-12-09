import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import auth, health, transcriptions, ws
from app.core.config import settings
from app.services.speech_service import speech_engine

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload Faster-Whisper model in background so healthchecks bind immediately."""
    preload_task: asyncio.Task[None] | None = None
    if settings.WHISPER_PRELOAD_ON_STARTUP:
        loop = asyncio.get_running_loop()

        async def _preload_background() -> None:
            try:
                await loop.run_in_executor(speech_engine.get_executor(), speech_engine.preload)
            except Exception as exc:
                logger.error("Failed to preload Whisper model on startup: %s", exc)

        preload_task = asyncio.create_task(_preload_background())
    yield
    if preload_task is not None and not preload_task.done():
        preload_task.cancel()
    speech_engine.shutdown()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title=settings.APP_NAME,
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Accept"],
    )

    api_prefix = settings.API_PREFIX.rstrip("/")
    app.include_router(health.router, prefix=api_prefix)
    app.include_router(auth.router, prefix=api_prefix)
    app.include_router(transcriptions.router, prefix=api_prefix)
    app.include_router(ws.router, prefix=api_prefix)

    @app.get("/", tags=["Root"])
    def root() -> dict[str, str]:
        return {
            "service": settings.APP_NAME,
            "docs": "/docs",
            "health": f"{api_prefix}/health",
        }

    return app


app = create_app()

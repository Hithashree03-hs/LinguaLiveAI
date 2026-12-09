import os
from collections.abc import Generator

# Ensure tests never fail on missing production secret
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("WHISPER_PRELOAD_ON_STARTUP", "false")
os.environ.setdefault(
    "JWT_SECRET_KEY",
    "test-only-ephemeral-signing-key-with-sufficient-entropy-123456",
)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.main import create_app


@pytest.fixture(scope="function")
def db_session() -> Generator[Session, None, None]:
    """Create a fresh isolated database schema per test."""
    test_db_url = os.environ.get("TEST_DATABASE_URL")
    if test_db_url:
        engine = create_engine(test_db_url, pool_pre_ping=True)
    else:
        engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture(scope="function")
def client(db_session: Session, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to the isolated test DB session."""
    from app.api.routes import ws as ws_module

    # Ensure WebSocket handler uses the same test database session factory
    monkeypatch.setattr(
        ws_module,
        "SessionLocal",
        lambda: Session(bind=db_session.get_bind()),
    )

    app = create_app()

    def override_get_db() -> Generator[Session, None, None]:
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def register_and_get_headers(
    client: TestClient,
    name: str = "Test User",
    email: str = "user@example.com",
    password: str = "Password123",
) -> tuple[dict[str, str], dict]:
    """Helper to register a user and return Authorization headers + token payload."""
    res = client.post(
        "/api/auth/register",
        json={"name": name, "email": email, "password": password},
    )
    assert res.status_code == 201, res.text
    data = res.json()
    return {"Authorization": f"Bearer {data['access_token']}"}, data

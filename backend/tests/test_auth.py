from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import hash_password
from app.models.user import User


def test_register_login_and_me_flow(client: TestClient, db_session: Session) -> None:
    register_res = client.post(
        "/api/auth/register",
        json={
            "name": "Aarav Sharma",
            "email": "Aarav@Example.com",
            "password": "StrongPass99",
        },
    )
    assert register_res.status_code == 201
    reg_body = register_res.json()
    assert reg_body["token_type"] == "bearer"
    assert reg_body["access_token"]
    assert reg_body["user"]["email"] == "aarav@example.com"
    assert reg_body["user"]["name"] == "Aarav Sharma"

    # Password must be hashed via bcrypt, never stored plaintext
    stored_user = db_session.scalar(select(User).where(User.email == "aarav@example.com"))
    assert stored_user is not None
    assert stored_user.password_hash != "StrongPass99"
    assert stored_user.password_hash.startswith("$2")

    # Duplicate email fails with 409 Conflict
    dup_res = client.post(
        "/api/auth/register",
        json={
            "name": "Another Aarav",
            "email": "aarav@example.com",
            "password": "StrongPass99",
        },
    )
    assert dup_res.status_code == 409

    # Login with valid credentials succeeds
    login_res = client.post(
        "/api/auth/login",
        json={"email": "aarav@example.com", "password": "StrongPass99"},
    )
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]

    # Protected /api/auth/me works with valid Bearer token
    me_res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "aarav@example.com"

    # Profile update works
    patch_res = client.patch(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {token}"},
        json={"name": "Aarav S.", "preferred_theme": "dark"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["name"] == "Aarav S."
    assert patch_res.json()["preferred_theme"] == "dark"


def test_login_invalid_credentials_and_missing_auth(client: TestClient) -> None:
    client.post(
        "/api/auth/register",
        json={"name": "Priya", "email": "priya@example.com", "password": "Password123"},
    )

    bad_pw = client.post(
        "/api/auth/login",
        json={"email": "priya@example.com", "password": "WrongPassword1"},
    )
    assert bad_pw.status_code == 401

    no_auth = client.get("/api/auth/me")
    assert no_auth.status_code == 401

    bad_token = client.get(
        "/api/auth/me",
        headers={"Authorization": "Bearer not.a.real.jwt"},
    )
    assert bad_token.status_code == 401


def test_login_matches_legacy_mixed_case_email_and_prevents_duplicate(
    client: TestClient,
    db_session: Session,
) -> None:
    # Older/imported rows can retain mixed-case addresses even though request
    # schemas now normalize incoming email addresses to lowercase.
    legacy_user = User(
        name="Eve Example",
        email="Eve311004@Gmail.com",
        password_hash=hash_password("StrongPass99"),
    )
    db_session.add(legacy_user)
    db_session.commit()

    login_res = client.post(
        "/api/auth/login",
        json={"email": "eve311004@gmail.com", "password": "StrongPass99"},
    )
    assert login_res.status_code == 200
    assert login_res.json()["user"]["id"] == str(legacy_user.id)
    assert db_session.get(User, legacy_user.id).email == "Eve311004@Gmail.com"

    duplicate_res = client.post(
        "/api/auth/register",
        json={
            "name": "Another Eve",
            "email": "eve311004@gmail.com",
            "password": "StrongPass99",
        },
    )
    assert duplicate_res.status_code == 409
    assert len(
        db_session.scalars(
            select(User).where(func.lower(func.trim(User.email)) == "eve311004@gmail.com")
        ).all()
    ) == 1


def test_register_validation_errors(client: TestClient) -> None:
    weak_pw = client.post(
        "/api/auth/register",
        json={"name": "Priya", "email": "priya2@example.com", "password": "passwordonly"},
    )
    assert weak_pw.status_code == 422

    bad_email = client.post(
        "/api/auth/register",
        json={"name": "Priya", "email": "not-an-email", "password": "Password123"},
    )
    assert bad_email.status_code == 422

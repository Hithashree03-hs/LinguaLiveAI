from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import create_access_token, hash_password, verify_password
from app.models.user import User
from app.schemas.auth import (
    TokenResponse,
    UserLoginRequest,
    UserRegisterRequest,
    UserResponse,
    UserUpdateRequest,
)


class EmailAlreadyRegisteredError(Exception):
    """Raised when registering with an email already in use."""


class InvalidCredentialsError(Exception):
    """Raised when login credentials do not match any user."""


def register_user(db: Session, payload: UserRegisterRequest) -> TokenResponse:
    """Create a new user with hashed password and return an access token."""
    existing = db.scalar(
        select(User).where(func.lower(func.trim(User.email)) == payload.email)
    )
    if existing is not None:
        raise EmailAlreadyRegisteredError("An account with this email already exists.")

    user = User(
        name=payload.name,
        email=payload.email,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token(subject=str(user.id))
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


def authenticate_user(db: Session, payload: UserLoginRequest) -> TokenResponse:
    """Authenticate an existing user and issue a fresh JWT access token."""
    user = db.scalar(
        select(User).where(func.lower(func.trim(User.email)) == payload.email)
    )
    if user is None or not verify_password(payload.password, user.password_hash):
        raise InvalidCredentialsError("Invalid email or password.")

    token = create_access_token(subject=str(user.id))
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))


def update_user_profile(db: Session, user: User, payload: UserUpdateRequest) -> User:
    """Update editable profile preferences for an authenticated user."""
    if payload.name is not None:
        user.name = payload.name
    if payload.preferred_theme is not None:
        user.preferred_theme = payload.preferred_theme

    db.add(user)
    db.commit()
    db.refresh(user)
    return user

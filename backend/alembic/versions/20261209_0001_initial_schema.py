"""Initial LinguaLive users and transcriptions schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-09 00:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column(
            "preferred_theme",
            sa.String(length=20),
            server_default="system",
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_users_email"), "users", ["email"], unique=True)

    op.create_table(
        "transcriptions",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("user_id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("transcript", sa.Text(), nullable=False),
        sa.Column("language", sa.String(length=64), nullable=False),
        sa.Column("duration", sa.Float(), server_default="0.0", nullable=False),
        sa.Column("client_request_id", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "user_id",
            "client_request_id",
            name="uq_transcription_user_client_request",
        ),
    )
    op.create_index(
        op.f("ix_transcriptions_created_at"),
        "transcriptions",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_transcriptions_language"),
        "transcriptions",
        ["language"],
        unique=False,
    )
    op.create_index(
        "ix_transcriptions_user_created",
        "transcriptions",
        ["user_id", "created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_transcriptions_user_id"),
        "transcriptions",
        ["user_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_transcriptions_user_id"), table_name="transcriptions")
    op.drop_index("ix_transcriptions_user_created", table_name="transcriptions")
    op.drop_index(op.f("ix_transcriptions_language"), table_name="transcriptions")
    op.drop_index(op.f("ix_transcriptions_created_at"), table_name="transcriptions")
    op.drop_table("transcriptions")
    op.drop_index(op.f("ix_users_email"), table_name="users")
    op.drop_table("users")

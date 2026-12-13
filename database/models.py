"""SQLAlchemy database models for CustomerMind AI."""

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    false,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from database.connection import Base


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Customer(Base):
    """Customer profile."""

    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint(
            "length(trim(name)) > 0 AND length(name) <= 150",
            name="ck_customers_name",
        ),
        CheckConstraint(
            "length(trim(email)) > 0 AND length(email) <= 255",
            name="ck_customers_email",
        ),
        CheckConstraint(
            "company IS NULL OR length(company) <= 150",
            name="ck_customers_company",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False
    )
    company: Mapped[str | None] = mapped_column(String(150))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    tickets: Mapped[list["Ticket"]] = relationship(
        back_populates="customer",
        cascade="all, delete-orphan",
    )


class Ticket(Base):
    """Customer support ticket."""

    __tablename__ = "tickets"
    __table_args__ = (
        Index("ix_tickets_status_priority", "status", "priority"),
        Index("ix_tickets_created_at", "created_at"),
        CheckConstraint(
            "length(trim(subject)) > 0 AND length(subject) <= 250",
            name="ck_tickets_subject",
        ),
        CheckConstraint("length(trim(description)) > 0", name="ck_tickets_description"),
        CheckConstraint(
            "priority IN ('low', 'medium', 'high', 'urgent')",
            name="ck_tickets_priority",
        ),
        CheckConstraint(
            "status IN ('open', 'in_progress', 'resolved', 'closed')",
            name="ck_tickets_status",
        ),
        CheckConstraint(
            "sentiment IS NULL OR sentiment IN ('positive', 'neutral', 'negative')",
            name="ck_tickets_sentiment",
        ),
        CheckConstraint(
            "category IS NULL OR category IN "
            "('account', 'billing', 'product', 'shipping', 'technical', 'other')",
            name="ck_tickets_category",
        ),
        CheckConstraint(
            "assigned_department IS NULL OR assigned_department IN "
            "('billing', 'customer_success', 'support', 'technical_support')",
            name="ck_tickets_department",
        ),
        CheckConstraint(
            "analysis_confidence IS NULL OR analysis_confidence BETWEEN 0 AND 1",
            name="ck_tickets_analysis_confidence",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    subject: Mapped[str] = mapped_column(String(250), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)

    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="CASCADE"),
        nullable=False,
    )

    category: Mapped[str | None] = mapped_column(String(100))
    priority: Mapped[str] = mapped_column(String(20), default="medium", nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="open", nullable=False)
    sentiment: Mapped[str | None] = mapped_column(String(30))
    assigned_department: Mapped[str | None] = mapped_column(String(100))
    category_is_manual: Mapped[bool] = mapped_column(
        default=False, server_default=false(), nullable=False
    )
    sentiment_is_manual: Mapped[bool] = mapped_column(
        default=False, server_default=false(), nullable=False
    )
    priority_is_manual: Mapped[bool] = mapped_column(
        default=False, server_default=false(), nullable=False
    )
    assigned_department_is_manual: Mapped[bool] = mapped_column(
        default=False, server_default=false(), nullable=False
    )
    analysis_confidence: Mapped[float | None] = mapped_column(Float)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )

    customer: Mapped["Customer"] = relationship(back_populates="tickets")
    conversations: Mapped[list["Conversation"]] = relationship(
        back_populates="ticket",
        cascade="all, delete-orphan",
    )


class Conversation(Base):
    """Message exchanged within a support ticket."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index("ix_conversations_ticket_created", "ticket_id", "created_at"),
        CheckConstraint(
            "sender_type IN ('customer', 'agent', 'ai')",
            name="ck_conversations_sender_type",
        ),
        CheckConstraint(
            "length(trim(message)) > 0",
            name="ck_conversations_message",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    ticket_id: Mapped[int] = mapped_column(
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
    )
    sender_type: Mapped[str] = mapped_column(String(20), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    ticket: Mapped["Ticket"] = relationship(back_populates="conversations")


class Document(Base):
    """Knowledge-base document metadata."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("uq_documents_content_hash", "content_hash", unique=True),
        CheckConstraint(
            "length(trim(filename)) > 0 AND length(filename) <= 255",
            name="ck_documents_filename",
        ),
        CheckConstraint(
            "length(trim(file_type)) > 0 AND length(file_type) <= 30",
            name="ck_documents_file_type",
        ),
        CheckConstraint(
            "status IN ('pending', 'processing', 'indexed', 'failed')",
            name="ck_documents_status",
        ),
        CheckConstraint("chunk_count >= 0", name="ck_documents_chunk_count"),
        CheckConstraint(
            "content_hash IS NULL OR length(content_hash) = 64",
            name="ck_documents_content_hash",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(30), nullable=False)
    status: Mapped[str] = mapped_column(String(30), default="pending", nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text)
    content_hash: Mapped[str | None] = mapped_column(String(64))
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )


class ReplyDraftRecord(Base):
    """Persist an editable reply draft and its human approval state."""

    __tablename__ = "reply_drafts"
    __table_args__ = (
        Index("ix_reply_drafts_ticket_created", "ticket_id", "created_at"),
        CheckConstraint(
            "tone IN ('professional', 'friendly', 'empathetic', 'concise')",
            name="ck_reply_drafts_tone",
        ),
        CheckConstraint(
            "status IN ('draft', 'approved')",
            name="ck_reply_drafts_status",
        ),
        CheckConstraint(
            "length(trim(reply_text)) > 0",
            name="ck_reply_drafts_text",
        ),
        CheckConstraint(
            "(status = 'draft' AND approved_by IS NULL AND approved_at IS NULL) OR "
            "(status = 'approved' AND approved_by IS NOT NULL AND approved_at IS NOT NULL)",
            name="ck_reply_drafts_approval",
        ),
    )

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid4())
    )
    ticket_id: Mapped[int] = mapped_column(
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
    )
    reply_text: Mapped[str] = mapped_column(Text, nullable=False)
    tone: Mapped[str] = mapped_column(String(20), nullable=False)
    sources: Mapped[list[dict[str, object]]] = mapped_column(
        JSON, default=list, nullable=False
    )
    status: Mapped[str] = mapped_column(String(20), default="draft", nullable=False)
    approved_by: Mapped[str | None] = mapped_column(String(150))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        nullable=False,
    )


class EvaluationRun(Base):
    """Persist repeatable RAG evaluation reports for history and comparison."""

    __tablename__ = "evaluation_runs"
    __table_args__ = (
        Index("ix_evaluation_runs_created", "created_at"),
        CheckConstraint(
            "provider IN ('groq', 'ollama')",
            name="ck_evaluation_runs_provider",
        ),
        CheckConstraint(
            "length(trim(model)) > 0 AND length(model) <= 150",
            name="ck_evaluation_runs_model",
        ),
        CheckConstraint("dataset_version >= 1", name="ck_evaluation_runs_version"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(20), nullable=False)
    model: Mapped[str] = mapped_column(String(150), nullable=False)
    dataset_version: Mapped[int] = mapped_column(Integer, nullable=False)
    report: Mapped[dict[str, object]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

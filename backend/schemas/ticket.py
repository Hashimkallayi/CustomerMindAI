"""Pydantic schemas for support ticket data."""

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from backend.schemas.common import APIModel, RequiredText

TicketCategory = Literal[
    "account", "billing", "product", "shipping", "technical", "other"
]
TicketPriority = Literal["low", "medium", "high", "urgent"]
TicketStatus = Literal["open", "in_progress", "resolved", "closed"]
TicketSentiment = Literal["positive", "neutral", "negative"]
TicketDepartment = Literal[
    "billing", "customer_success", "support", "technical_support"
]


class TicketCreate(APIModel):
    """Validated request data for creating a support ticket."""

    customer_id: int = Field(gt=0)
    subject: RequiredText = Field(max_length=250)
    description: RequiredText = Field(max_length=100_000)
    analyze_with_ai: bool = False


class TicketAnalysisUpdate(APIModel):
    """Validated analysis fields assigned to an existing ticket."""

    category: TicketCategory
    sentiment: TicketSentiment
    priority: TicketPriority
    assigned_department: TicketDepartment


class TicketManualOverride(APIModel):
    """Request to confirm one AI-classified field or release its manual lock."""

    field_name: Literal["category", "sentiment", "priority", "assigned_department"]
    value: str | None = None
    enabled: bool = True

    @model_validator(mode="after")
    def require_override_value(self) -> "TicketManualOverride":
        """Require a validated classification when confirming a manual override."""

        if self.enabled and self.value is None:
            raise ValueError("A value is required when enabling a human override.")
        return self


class TicketRead(APIModel):
    """Support ticket data returned by the API."""

    id: int
    customer_id: int
    subject: str
    description: str
    category: TicketCategory | None
    priority: TicketPriority
    status: TicketStatus
    sentiment: TicketSentiment | None
    assigned_department: TicketDepartment | None
    category_is_manual: bool
    sentiment_is_manual: bool
    priority_is_manual: bool
    assigned_department_is_manual: bool
    analysis_confidence: float | None
    created_at: datetime
    resolved_at: datetime | None
    updated_at: datetime

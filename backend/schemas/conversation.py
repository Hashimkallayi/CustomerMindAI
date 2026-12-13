"""Pydantic schemas for ticket conversation messages."""

from datetime import datetime
from typing import Literal

from pydantic import Field

from backend.schemas.common import APIModel, RequiredText


class ConversationCreate(APIModel):
    """Validated request data for adding a conversation message."""

    ticket_id: int = Field(gt=0)
    sender_type: Literal["customer", "agent", "ai"]
    message: RequiredText = Field(max_length=100_000)


class ConversationRead(APIModel):
    """Conversation message data returned by the API."""

    id: int
    ticket_id: int
    sender_type: Literal["customer", "agent", "ai"]
    message: str
    created_at: datetime

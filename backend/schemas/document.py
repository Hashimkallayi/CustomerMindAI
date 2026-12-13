"""Pydantic schemas for knowledge-base document metadata."""

from datetime import datetime
from typing import Literal

from pydantic import Field

from backend.schemas.common import APIModel, RequiredText

DocumentStatus = Literal["pending", "processing", "indexed", "failed"]


class DocumentCreate(APIModel):
    """Validated request data for registering a document."""

    filename: RequiredText = Field(max_length=255)
    file_type: RequiredText = Field(max_length=30)


class DocumentRead(APIModel):
    """Document metadata returned by the API."""

    id: int
    filename: str
    file_type: str
    status: DocumentStatus
    chunk_count: int = Field(ge=0)
    error_message: str | None
    content_hash: str | None
    uploaded_at: datetime

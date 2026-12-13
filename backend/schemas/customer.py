"""Pydantic schemas for customer data."""

from datetime import datetime

from pydantic import Field, field_validator

from backend.schemas.common import APIModel, RequiredText
from database.validation import normalize_email


class CustomerCreate(APIModel):
    """Validated request data for creating a customer."""

    name: RequiredText = Field(max_length=150)
    email: str = Field(max_length=255)
    company: str | None = Field(default=None, max_length=150)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str) -> str:
        """Normalize and validate the customer's email address."""

        return normalize_email(value)

    @field_validator("company")
    @classmethod
    def normalize_company(cls, value: str | None) -> str | None:
        """Treat a whitespace-only company as an omitted optional value."""

        return value or None


class CustomerRead(APIModel):
    """Customer data returned by the API."""

    id: int
    name: str
    email: str
    company: str | None
    created_at: datetime

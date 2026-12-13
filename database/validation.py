"""Shared validation rules for database-facing input."""

import re

PRIORITIES = ("low", "medium", "high", "urgent")
TICKET_STATUSES = ("open", "in_progress", "resolved", "closed")
TICKET_CATEGORIES = (
    "account",
    "billing",
    "product",
    "shipping",
    "technical",
    "other",
)
SENTIMENTS = ("positive", "neutral", "negative")
DEPARTMENTS = ("billing", "customer_success", "support", "technical_support")
SENDER_TYPES = ("customer", "agent", "ai")
DOCUMENT_STATUSES = ("pending", "processing", "indexed", "failed")

_EMAIL_PATTERN = re.compile(
    r"^[^@\s]+@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$"
)


def clean_required_text(
    value: str,
    field_name: str,
    max_length: int,
) -> str:
    """Trim and validate a required string before persistence."""

    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string.")

    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} cannot exceed {max_length} characters.")
    return cleaned


def normalize_email(value: str) -> str:
    """Normalize and validate an email address without external dependencies."""

    email = clean_required_text(value, "Email", 255).lower()
    if not _EMAIL_PATTERN.fullmatch(email):
        raise ValueError("Email address is invalid.")
    return email


def normalize_choice(value: str, field_name: str, choices: tuple[str, ...]) -> str:
    """Normalize a string value and ensure it is in the allowed choices."""

    normalized = clean_required_text(value, field_name, 100).lower()
    if normalized not in choices:
        allowed = ", ".join(choices)
        raise ValueError(f"{field_name} must be one of: {allowed}.")
    return normalized


def validate_pagination(limit: int, offset: int = 0) -> None:
    """Reject invalid or unbounded repository pagination arguments."""

    if not isinstance(limit, int) or limit < 1 or limit > 500:
        raise ValueError("Limit must be between 1 and 500.")
    if not isinstance(offset, int) or offset < 0:
        raise ValueError("Offset cannot be negative.")

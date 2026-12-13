"""Tests for request schemas and synthetic database seed generation."""

import pytest
from pydantic import ValidationError
from sqlalchemy import func, select

from backend.schemas import (
    ConversationCreate,
    ConversationRead,
    CustomerCreate,
    CustomerRead,
    DocumentCreate,
    DocumentRead,
    TicketAnalysisUpdate,
    TicketCreate,
    TicketManualOverride,
    TicketRead,
)
from database.models import Conversation, Customer, Ticket
from database.repositories.conversation_repository import ConversationRepository
from database.repositories.customer_repository import CustomerRepository
from database.repositories.document_repository import DocumentRepository
from database.repositories.ticket_repository import TicketRepository
from database.seed import seed_synthetic_data


def test_customer_schema_normalizes_and_validates_email():
    customer = CustomerCreate(
        name="  Alex Morgan  ",
        email="  ALEX@example.test ",
        company=" ",
    )
    assert customer.name == "Alex Morgan"
    assert customer.email == "alex@example.test"
    assert customer.company is None

    with pytest.raises(ValidationError):
        CustomerCreate(name="Missing", email="invalid")


@pytest.mark.parametrize(
    "schema_data",
    [
        {"customer_id": 0, "subject": "Question", "description": "Help"},
        {"customer_id": 1, "subject": " ", "description": "Help"},
        {"customer_id": 1, "subject": "Question", "description": ""},
    ],
)
def test_ticket_schema_rejects_invalid_required_fields(schema_data):
    with pytest.raises(ValidationError):
        TicketCreate(**schema_data)


def test_related_schemas_validate_enums_and_required_fields():
    assert TicketAnalysisUpdate(
        category="technical",
        sentiment="negative",
        priority="urgent",
        assigned_department="technical_support",
    )
    assert ConversationCreate(
        ticket_id=1,
        sender_type="customer",
        message="I need assistance.",
    )
    assert DocumentCreate(filename="guide.pdf", file_type="pdf")

    with pytest.raises(ValidationError):
        ConversationCreate(ticket_id=1, sender_type="system", message="No.")
    with pytest.raises(ValidationError):
        TicketAnalysisUpdate(
            category="unknown",
            sentiment="neutral",
            priority="low",
            assigned_department="support",
        )
    assert TicketManualOverride(field_name="category", value="billing", enabled=True)
    assert TicketManualOverride(field_name="category", enabled=False)
    with pytest.raises(ValidationError):
        TicketManualOverride(field_name="category", enabled=True)


def test_read_schemas_serialize_orm_models(db_session):
    customer = CustomerRepository.create(
        db_session, "Morgan Riley", "morgan@example.test"
    )
    ticket = TicketRepository.create(
        db_session, customer.id, "Account question", "Please help with account access."
    )
    conversation = ConversationRepository.create(
        db_session, ticket.id, "customer", "I cannot access the account."
    )
    document = DocumentRepository.create(db_session, "Guide.pdf", "pdf")
    db_session.flush()

    assert CustomerRead.model_validate(customer).email == "morgan@example.test"
    assert TicketRead.model_validate(ticket).customer_id == customer.id
    assert TicketRead.model_validate(ticket).category_is_manual is False
    assert ConversationRead.model_validate(conversation).ticket_id == ticket.id
    assert DocumentRead.model_validate(document).filename == "Guide.pdf"


def test_synthetic_seed_covers_ticket_attributes_and_is_idempotent(db_session):
    summary = seed_synthetic_data(
        db_session,
        customer_count=12,
        tickets_per_customer=3,
        seed=42,
    )
    db_session.commit()

    assert (summary.customers, summary.tickets, summary.conversations) == (
        12,
        36,
        108,
    )
    assert db_session.scalar(select(func.count()).select_from(Customer)) == 12
    assert db_session.scalar(select(func.count()).select_from(Ticket)) == 36
    assert db_session.scalar(select(func.count()).select_from(Conversation)) == 108

    tickets = list(db_session.scalars(select(Ticket)))
    assert {ticket.priority for ticket in tickets} == {
        "low",
        "medium",
        "high",
        "urgent",
    }
    assert {ticket.status for ticket in tickets} == {
        "open",
        "in_progress",
        "resolved",
        "closed",
    }
    assert all(
        (ticket.resolved_at is not None) == (ticket.status in {"resolved", "closed"})
        for ticket in tickets
    )
    assert {ticket.category for ticket in tickets} == {
        "account",
        "billing",
        "product",
        "shipping",
        "technical",
        "other",
    }
    assert {ticket.sentiment for ticket in tickets} == {
        "positive",
        "neutral",
        "negative",
    }
    assert {ticket.assigned_department for ticket in tickets} == {
        "billing",
        "customer_success",
        "support",
        "technical_support",
    }
    assert all(
        customer.email.endswith("@example.test")
        for customer in db_session.scalars(select(Customer))
    )

    repeated = seed_synthetic_data(
        db_session,
        customer_count=12,
        tickets_per_customer=3,
        seed=42,
    )
    assert (repeated.customers, repeated.tickets, repeated.conversations) == (
        0,
        0,
        0,
    )


@pytest.mark.parametrize(
    ("customer_count", "tickets_per_customer"),
    [(0, 3), (1, 21)],
)
def test_synthetic_seed_rejects_unreasonable_sizes(
    db_session, customer_count, tickets_per_customer
):
    with pytest.raises(ValueError):
        seed_synthetic_data(
            db_session,
            customer_count=customer_count,
            tickets_per_customer=tickets_per_customer,
        )

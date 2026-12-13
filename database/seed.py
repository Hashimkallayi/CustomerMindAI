"""Reproducible, explicitly synthetic customer-support seed data."""

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Conversation, Customer, Ticket
from database.validation import (
    DEPARTMENTS,
    PRIORITIES,
    SENTIMENTS,
    TICKET_CATEGORIES,
    TICKET_STATUSES,
)

_FIRST_NAMES = (
    "Avery",
    "Jordan",
    "Morgan",
    "Riley",
    "Taylor",
    "Casey",
    "Quinn",
    "Jamie",
    "Cameron",
    "Drew",
    "Robin",
    "Skyler",
)
_LAST_NAMES = (
    "Rivera",
    "Chen",
    "Patel",
    "Brooks",
    "Kim",
    "Morgan",
    "Reed",
    "Bailey",
    "Singh",
    "Parker",
    "Diaz",
    "Shah",
)
_COMPANIES = (
    "Northstar Design",
    "Cedar Grove Studio",
    "Brightline Works",
    "Juniper Systems",
    "Harbor & Pine",
    "Silver Fern Labs",
)
_SUBJECTS = {
    "account": ("Unable to update account details", "Account access question"),
    "billing": ("Question about the latest invoice", "Billing plan adjustment"),
    "product": ("Request for a product feature", "Help using a product setting"),
    "shipping": ("Delivery status request", "Question about a shipment"),
    "technical": ("Unexpected application error", "Integration setup assistance"),
    "other": ("General support question", "Help with a recent request"),
}
_DESCRIPTIONS = {
    "account": "The account settings page does not retain the change after saving.",
    "billing": "The latest invoice needs clarification before the next renewal.",
    "product": "The customer would like guidance on a product workflow.",
    "shipping": "The tracking page has not shown a recent delivery update.",
    "technical": "The issue occurs while using the documented application flow.",
    "other": "The customer is looking for help with a general service question.",
}


@dataclass(frozen=True)
class SeedSummary:
    """Counts of newly added synthetic records."""

    customers: int
    tickets: int
    conversations: int


def seed_synthetic_data(
    session: Session,
    customer_count: int = 12,
    tickets_per_customer: int = 3,
    seed: int = 2026,
) -> SeedSummary:
    """Add reproducible synthetic records; leave transaction control to caller."""

    if not 1 <= customer_count <= 1000:
        raise ValueError("Customer count must be between 1 and 1000.")
    if not 1 <= tickets_per_customer <= 20:
        raise ValueError("Tickets per customer must be between 1 and 20.")

    generator = random.Random(seed)
    now = datetime.now(UTC)
    added_customers = 0
    added_tickets = 0
    added_conversations = 0
    ticket_index = 0

    for customer_number in range(1, customer_count + 1):
        email = f"cm-synthetic-{customer_number:04d}@example.test"
        customer = session.scalar(select(Customer).where(Customer.email == email))
        if customer is None:
            first_name = _FIRST_NAMES[(customer_number - 1) % len(_FIRST_NAMES)]
            last_name = _LAST_NAMES[(customer_number - 1) % len(_LAST_NAMES)]
            customer = Customer(
                name=f"{first_name} {last_name}",
                email=email,
                company=_COMPANIES[(customer_number - 1) % len(_COMPANIES)],
            )
            session.add(customer)
            session.flush()
            added_customers += 1
        else:
            continue

        for _ in range(tickets_per_customer):
            category = TICKET_CATEGORIES[ticket_index % len(TICKET_CATEGORIES)]
            subject_options = _SUBJECTS[category]
            subject = subject_options[ticket_index % len(subject_options)]
            created_at = now - timedelta(
                days=generator.randint(1, 90),
                hours=generator.randint(0, 20),
            )
            status = TICKET_STATUSES[ticket_index % len(TICKET_STATUSES)]
            resolved_at = (
                created_at + timedelta(hours=generator.randint(1, 72))
                if status in {"resolved", "closed"}
                else None
            )
            ticket = Ticket(
                customer_id=customer.id,
                subject=subject,
                description=_DESCRIPTIONS[category],
                category=category,
                priority=PRIORITIES[ticket_index % len(PRIORITIES)],
                status=status,
                sentiment=SENTIMENTS[ticket_index % len(SENTIMENTS)],
                assigned_department=DEPARTMENTS[ticket_index % len(DEPARTMENTS)],
                created_at=created_at,
                updated_at=resolved_at or created_at + timedelta(hours=1),
                resolved_at=resolved_at,
            )
            session.add(ticket)
            session.flush()
            added_tickets += 1

            exchange = (
                (
                    "customer",
                    f"Hello, I need help with: {subject.lower()}.",
                ),
                (
                    "ai" if ticket_index % 3 == 0 else "agent",
                    (
                        "Thanks for the details. We are reviewing this request "
                        "and will share the next steps."
                    ),
                ),
                (
                    "customer",
                    "Thank you. Please let me know if you need more information.",
                ),
            )
            for message_number, (sender_type, message) in enumerate(exchange):
                session.add(
                    Conversation(
                        ticket_id=ticket.id,
                        sender_type=sender_type,
                        message=message,
                        created_at=created_at + timedelta(minutes=message_number * 12),
                    )
                )
                added_conversations += 1
            ticket_index += 1

    session.flush()
    return SeedSummary(
        customers=added_customers,
        tickets=added_tickets,
        conversations=added_conversations,
    )

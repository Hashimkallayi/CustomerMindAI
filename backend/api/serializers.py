"""Reusable API serializers for database-backed support records."""

from sqlalchemy.orm import Session

from backend.schemas.application import TicketDetail, TicketListItem
from backend.schemas.conversation import ConversationRead
from backend.schemas.customer import CustomerRead
from backend.schemas.ticket import TicketRead
from database.models import Ticket
from database.repositories.conversation_repository import ConversationRepository


def ticket_list_item(ticket: Ticket) -> TicketListItem:
    """Serialize a ticket with safe customer display data."""

    customer = ticket.customer
    data = TicketRead.model_validate(ticket).model_dump()
    data.update(
        customer_name=customer.name,
        customer_company=customer.company,
        is_synthetic=customer.email.endswith("@example.test"),
    )
    return TicketListItem.model_validate(data)


def ticket_detail(db: Session, ticket: Ticket) -> TicketDetail:
    """Build a full ticket response with ordered conversations."""

    customer = ticket.customer
    data = TicketRead.model_validate(ticket).model_dump()
    data.update(
        customer=CustomerRead.model_validate(customer).model_dump(),
        is_synthetic=customer.email.endswith("@example.test"),
        conversations=[
            ConversationRead.model_validate(message).model_dump()
            for message in ConversationRepository.get_by_ticket(db, ticket.id)
        ],
    )
    return TicketDetail.model_validate(data)

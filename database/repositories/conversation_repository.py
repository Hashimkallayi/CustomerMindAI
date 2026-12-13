"""Database operations for ticket conversations."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Conversation
from database.validation import (
    SENDER_TYPES,
    clean_required_text,
    normalize_choice,
    validate_pagination,
)


class ConversationRepository:
    """Encapsulate conversation database operations."""

    @staticmethod
    def create(
        db: Session,
        ticket_id: int,
        sender_type: str,
        message: str,
    ) -> Conversation:
        """Save a message to a ticket conversation."""

        if not isinstance(ticket_id, int) or ticket_id < 1:
            raise ValueError("Ticket ID must be a positive integer.")
        sender_type = normalize_choice(sender_type, "Sender type", SENDER_TYPES)
        message = clean_required_text(message, "Message", 100_000)

        conversation = Conversation(
            ticket_id=ticket_id,
            sender_type=sender_type,
            message=message,
        )

        db.add(conversation)
        db.flush()
        return conversation

    @staticmethod
    def get_by_ticket(
        db: Session,
        ticket_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Conversation]:
        """Retrieve messages in chronological order."""

        validate_pagination(limit, offset)
        statement = (
            select(Conversation)
            .where(Conversation.ticket_id == ticket_id)
            .order_by(
                Conversation.created_at.asc(),
                Conversation.id.asc(),
            )
            .limit(limit)
            .offset(offset)
        )

        return list(db.scalars(statement).all())

    @staticmethod
    def count_by_ticket(db: Session, ticket_id: int) -> int:
        """Count messages belonging to a ticket."""

        if not isinstance(ticket_id, int) or ticket_id < 1:
            raise ValueError("Ticket ID must be a positive integer.")

        from sqlalchemy import func

        statement = (
            select(func.count())
            .select_from(Conversation)
            .where(Conversation.ticket_id == ticket_id)
        )

        return db.scalar(statement) or 0

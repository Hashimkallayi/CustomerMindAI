"""Database operations for support tickets."""

from datetime import UTC, datetime

from sqlalchemy import Select, func, or_, select
from sqlalchemy.orm import Session, joinedload

from database.models import Ticket
from database.validation import (
    DEPARTMENTS,
    PRIORITIES,
    SENTIMENTS,
    TICKET_CATEGORIES,
    TICKET_STATUSES,
    clean_required_text,
    normalize_choice,
    validate_pagination,
)


class TicketRepository:
    """Encapsulate support ticket database operations."""

    @staticmethod
    def create(
        db: Session,
        customer_id: int,
        subject: str,
        description: str,
    ) -> Ticket:
        """Create a new support ticket."""

        subject = clean_required_text(subject, "Subject", 250)
        description = clean_required_text(description, "Description", 100_000)
        if not isinstance(customer_id, int) or customer_id < 1:
            raise ValueError("Customer ID must be a positive integer.")

        ticket = Ticket(
            customer_id=customer_id,
            subject=subject,
            description=description,
        )

        db.add(ticket)
        db.flush()
        return ticket

    @staticmethod
    def get_by_id(db: Session, ticket_id: int) -> Ticket | None:
        """Retrieve a ticket with its customer and conversations."""

        statement = (
            select(Ticket)
            .options(
                joinedload(Ticket.customer),
                joinedload(Ticket.conversations),
            )
            .where(Ticket.id == ticket_id)
        )

        return db.scalars(statement).unique().first()

    @staticmethod
    def list_all(
        db: Session,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
        priority: str | None = None,
        category: str | None = None,
        assigned_department: str | None = None,
        search: str | None = None,
    ) -> list[Ticket]:
        """List tickets with optional filters and pagination."""

        validate_pagination(limit, offset)
        statement = select(Ticket).options(joinedload(Ticket.customer))
        statement = TicketRepository._apply_filters(
            statement,
            status=status,
            priority=priority,
            category=category,
            assigned_department=assigned_department,
            search=search,
        )

        statement = (
            statement.order_by(Ticket.created_at.desc()).limit(limit).offset(offset)
        )

        return list(db.scalars(statement).unique().all())

    @staticmethod
    def count_all(
        db: Session,
        *,
        status: str | None = None,
        priority: str | None = None,
        category: str | None = None,
        assigned_department: str | None = None,
        search: str | None = None,
    ) -> int:
        """Count tickets matching the same filters used for pagination."""

        statement = select(func.count()).select_from(Ticket)
        statement = TicketRepository._apply_filters(
            statement,
            status=status,
            priority=priority,
            category=category,
            assigned_department=assigned_department,
            search=search,
        )
        return int(db.scalar(statement) or 0)

    @staticmethod
    def _apply_filters(
        statement: Select,
        *,
        status: str | None,
        priority: str | None,
        category: str | None,
        assigned_department: str | None,
        search: str | None,
    ) -> Select:
        """Validate and apply shared ticket filters."""

        if status is not None:
            status = normalize_choice(status, "Status", TICKET_STATUSES)
            statement = statement.where(Ticket.status == status)
        if priority is not None:
            priority = normalize_choice(priority, "Priority", PRIORITIES)
            statement = statement.where(Ticket.priority == priority)
        if category is not None:
            category = normalize_choice(category, "Category", TICKET_CATEGORIES)
            statement = statement.where(Ticket.category == category)
        if assigned_department is not None:
            assigned_department = normalize_choice(
                assigned_department, "Department", DEPARTMENTS
            )
            statement = statement.where(
                Ticket.assigned_department == assigned_department
            )
        if search is not None:
            search = clean_required_text(search, "Search", 200)
            escaped_search = (
                search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            pattern = f"%{escaped_search}%"
            statement = statement.where(
                or_(
                    Ticket.subject.ilike(pattern, escape="\\"),
                    Ticket.description.ilike(pattern, escape="\\"),
                )
            )
        return statement

    @staticmethod
    def update_analysis(
        db: Session,
        ticket_id: int,
        category: str,
        sentiment: str,
        priority: str,
        assigned_department: str,
        confidence: float | None = None,
    ) -> Ticket | None:
        """Update AI analysis without replacing any human-confirmed fields."""

        category = normalize_choice(category, "Category", TICKET_CATEGORIES)
        sentiment = normalize_choice(sentiment, "Sentiment", SENTIMENTS)
        priority = normalize_choice(priority, "Priority", PRIORITIES)
        assigned_department = normalize_choice(
            assigned_department, "Department", DEPARTMENTS
        )
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            raise ValueError("Analysis confidence must be between 0 and 1.")

        ticket = db.get(Ticket, ticket_id)

        if ticket is None:
            return None

        if not ticket.category_is_manual:
            ticket.category = category
        if not ticket.sentiment_is_manual:
            ticket.sentiment = sentiment
        if not ticket.priority_is_manual:
            ticket.priority = priority
        if not ticket.assigned_department_is_manual:
            ticket.assigned_department = assigned_department
        if confidence is not None:
            ticket.analysis_confidence = float(confidence)

        db.flush()
        return ticket

    @staticmethod
    def set_human_override(
        db: Session,
        ticket_id: int,
        field_name: str,
        value: str | None,
        *,
        enabled: bool = True,
    ) -> Ticket | None:
        """Set or clear a human lock for one supported classification field."""

        field_choices = {
            "category": ("category_is_manual", TICKET_CATEGORIES),
            "sentiment": ("sentiment_is_manual", SENTIMENTS),
            "priority": ("priority_is_manual", PRIORITIES),
            "assigned_department": ("assigned_department_is_manual", DEPARTMENTS),
        }
        if field_name not in field_choices:
            raise ValueError("Field must be a supported ticket classification.")
        if not isinstance(enabled, bool):
            raise TypeError("Enabled must be a boolean.")
        manual_field, choices = field_choices[field_name]
        normalized_value = (
            normalize_choice(value, field_name.replace("_", " ").title(), choices)
            if value is not None
            else None
        )
        if enabled and normalized_value is None:
            raise ValueError("A value is required when enabling a human override.")

        ticket = db.get(Ticket, ticket_id)
        if ticket is None:
            return None

        if normalized_value is not None:
            setattr(ticket, field_name, normalized_value)
        setattr(ticket, manual_field, enabled)
        db.flush()
        return ticket

    @staticmethod
    def update_status(db: Session, ticket_id: int, status: str) -> Ticket | None:
        """Update ticket status and maintain its resolution timestamp."""

        status = normalize_choice(status, "Status", TICKET_STATUSES)
        ticket = db.get(Ticket, ticket_id)
        if ticket is None:
            return None

        was_resolved = ticket.status in {"resolved", "closed"}
        is_resolved = status in {"resolved", "closed"}
        if is_resolved and not was_resolved:
            ticket.resolved_at = datetime.now(UTC)
        elif not is_resolved:
            ticket.resolved_at = None
        ticket.status = status
        db.flush()
        return ticket

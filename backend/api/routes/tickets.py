"""Ticket list, workflow, and intelligence endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ai_engine.ticket_intelligence import TicketIntelligenceService
from backend.api.serializers import ticket_detail, ticket_list_item
from backend.dependencies.runtime import get_db
from backend.schemas.application import (
    TicketAnalysisRead,
    TicketDetail,
    TicketPage,
    TicketStatusUpdate,
)
from backend.schemas.ticket import (
    TicketCategory,
    TicketCreate,
    TicketDepartment,
    TicketManualOverride,
    TicketPriority,
    TicketRead,
    TicketStatus,
)
from database.repositories.ticket_repository import TicketRepository

router = APIRouter(prefix="/tickets", tags=["tickets"])


@router.get("", response_model=TicketPage)
def list_tickets(
    status: TicketStatus | None = None,
    priority: TicketPriority | None = None,
    category: TicketCategory | None = None,
    assigned_department: TicketDepartment | None = None,
    search: str | None = Query(default=None, min_length=1, max_length=200),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> TicketPage:
    """Search and filter tickets using validated pagination."""

    filters = {
        "status": status,
        "priority": priority,
        "category": category,
        "assigned_department": assigned_department,
        "search": search,
    }
    try:
        tickets = TicketRepository.list_all(
            db,
            limit=limit,
            offset=offset,
            **filters,
        )
        total = TicketRepository.count_all(db, **filters)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return TicketPage(
        items=[ticket_list_item(ticket) for ticket in tickets],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("", response_model=TicketDetail, status_code=201)
def create_ticket(
    payload: TicketCreate,
    db: Session = Depends(get_db),
) -> TicketDetail:
    """Create a ticket, optionally analyzing it before committing."""

    try:
        if payload.analyze_with_ai:
            result = TicketIntelligenceService().create_and_analyze(
                db,
                payload.customer_id,
                payload.subject,
                payload.description,
            )
            ticket_id = result.ticket_id
        else:
            ticket = TicketRepository.create(
                db,
                payload.customer_id,
                payload.subject,
                payload.description,
            )
            ticket_id = ticket.id
        db.commit()
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=404, detail="Customer was not found."
        ) from error
    except ValueError as error:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(error)) from error

    ticket = TicketRepository.get_by_id(db, ticket_id)
    if ticket is None:
        raise HTTPException(
            status_code=500, detail="Created ticket could not be loaded."
        )
    return ticket_detail(db, ticket)


@router.get("/{ticket_id}", response_model=TicketDetail)
def get_ticket(
    ticket_id: int,
    db: Session = Depends(get_db),
) -> TicketDetail:
    """Return ticket, customer, and chronological conversation details."""

    ticket = TicketRepository.get_by_id(db, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket was not found.")
    return ticket_detail(db, ticket)


@router.patch("/{ticket_id}/status", response_model=TicketRead)
def update_ticket_status(
    ticket_id: int,
    payload: TicketStatusUpdate,
    db: Session = Depends(get_db),
) -> TicketRead:
    """Update status while keeping resolution timestamps consistent."""

    ticket = TicketRepository.update_status(db, ticket_id, payload.status)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket was not found.")
    db.commit()
    db.refresh(ticket)
    return TicketRead.model_validate(ticket)


@router.post("/{ticket_id}/analysis", response_model=TicketAnalysisRead)
def analyze_ticket(
    ticket_id: int,
    db: Session = Depends(get_db),
) -> TicketAnalysisRead:
    """Run local ticket intelligence without overwriting manual confirmations."""

    result = TicketIntelligenceService().analyze(db, ticket_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Ticket was not found.")
    db.commit()
    return TicketAnalysisRead(
        ticket_id=result.ticket_id,
        prediction=result.prediction,
        preserved_manual_fields=list(result.preserved_manual_fields),
    )


@router.put("/{ticket_id}/overrides", response_model=TicketRead)
def set_ticket_override(
    ticket_id: int,
    payload: TicketManualOverride,
    db: Session = Depends(get_db),
) -> TicketRead:
    """Confirm or release one human-owned classification field."""

    try:
        ticket = TicketRepository.set_human_override(
            db,
            ticket_id,
            payload.field_name,
            payload.value,
            enabled=payload.enabled,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket was not found.")
    db.commit()
    db.refresh(ticket)
    return TicketRead.model_validate(ticket)

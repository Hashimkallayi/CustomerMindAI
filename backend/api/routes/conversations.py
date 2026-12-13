"""Ticket conversation endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.dependencies.runtime import get_db
from backend.schemas.conversation import ConversationCreate, ConversationRead
from database.models import Ticket
from database.repositories.conversation_repository import ConversationRepository

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get("", response_model=list[ConversationRead])
def list_conversations(
    ticket_id: int = Query(gt=0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[ConversationRead]:
    """Return messages for one ticket in chronological order."""

    if db.get(Ticket, ticket_id) is None:
        raise HTTPException(status_code=404, detail="Ticket was not found.")
    messages = ConversationRepository.get_by_ticket(
        db, ticket_id, limit=limit, offset=offset
    )
    return [ConversationRead.model_validate(message) for message in messages]


@router.post("", response_model=ConversationRead, status_code=201)
def create_conversation(
    payload: ConversationCreate,
    db: Session = Depends(get_db),
) -> ConversationRead:
    """Append a validated customer or agent message to a ticket."""

    try:
        message = ConversationRepository.create(
            db,
            payload.ticket_id,
            payload.sender_type,
            payload.message,
        )
        db.commit()
        db.refresh(message)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(status_code=404, detail="Ticket was not found.") from error
    except ValueError as error:
        db.rollback()
        raise HTTPException(status_code=422, detail=str(error)) from error
    return ConversationRead.model_validate(message)

"""Persisted reply-draft editing and human approval endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_engine.llm.base import LLMConfigurationError, LLMProviderError
from ai_engine.rag.documents import DocumentProcessingError
from ai_engine.rag.embeddings import EmbeddingError
from ai_engine.rag.pipeline import Citation
from ai_engine.rag.vector_store import VectorStoreError
from ai_engine.replies import ReplyDraft, ReplyDraftService, ReplyTone
from backend.dependencies.runtime import ApplicationRuntime, get_db, get_runtime
from backend.schemas.application import (
    CitationRead,
    ReplyApprovalRequest,
    ReplyDraftResponse,
    ReplyEditRequest,
    ReplyGenerateRequest,
)
from database.models import ReplyDraftRecord

router = APIRouter(prefix="/replies", tags=["AI replies"])


def _citation_from_source(source: dict[str, object]) -> Citation:
    """Reconstruct a validated citation from persisted source metadata."""

    page_number = source.get("page_number")
    return Citation(
        source_id=str(source["source_id"]),
        document_id=int(source["document_id"]),
        filename=str(source["filename"]),
        page_number=int(page_number) if page_number is not None else None,
        chunk_index=int(source["chunk_index"]),
    )


def _response(record: ReplyDraftRecord) -> ReplyDraftResponse:
    """Serialize a persisted draft and its source references."""

    citations = [_citation_from_source(source) for source in record.sources]
    return ReplyDraftResponse(
        id=record.id,
        ticket_id=record.ticket_id,
        text=record.reply_text,
        tone=record.tone,
        sources=[
            CitationRead(
                source_id=citation.source_id,
                document_id=citation.document_id,
                filename=citation.filename,
                page_number=citation.page_number,
                chunk_index=citation.chunk_index,
                label=citation.label,
            )
            for citation in citations
        ],
        status=record.status,
        approved_by=record.approved_by,
        approved_at=record.approved_at,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _as_draft(record: ReplyDraftRecord) -> ReplyDraft:
    """Adapt persisted draft state to the shared reply workflow methods."""

    return ReplyDraft(
        ticket_id=record.ticket_id,
        text=record.reply_text,
        tone=ReplyTone(record.tone),
        sources=tuple(_citation_from_source(source) for source in record.sources),
        approved=record.status == "approved",
        approved_by=record.approved_by,
        approved_at=record.approved_at,
    )


@router.get("", response_model=list[ReplyDraftResponse])
def list_reply_drafts(
    ticket_id: int = Query(gt=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[ReplyDraftResponse]:
    """Return recently generated drafts for a ticket."""

    records = db.scalars(
        select(ReplyDraftRecord)
        .where(ReplyDraftRecord.ticket_id == ticket_id)
        .order_by(ReplyDraftRecord.created_at.desc())
        .limit(limit)
    ).all()
    return [_response(record) for record in records]


@router.post("", response_model=ReplyDraftResponse, status_code=201)
def generate_reply(
    payload: ReplyGenerateRequest,
    db: Session = Depends(get_db),
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> ReplyDraftResponse:
    """Generate and persist a draft; no customer message is sent."""

    try:
        services = runtime.rag_services()
        generated = ReplyDraftService(
            services.pipeline,
            services.llm_provider,
        ).generate(db, payload.ticket_id, payload.tone)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (LLMProviderError, EmbeddingError, VectorStoreError) as error:
        raise HTTPException(
            status_code=503,
            detail="Reply generation is currently unavailable.",
        ) from error
    except (LLMConfigurationError, DocumentProcessingError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    record = ReplyDraftRecord(
        ticket_id=generated.ticket_id,
        reply_text=generated.text,
        tone=generated.tone.value,
        sources=[
            {
                "source_id": citation.source_id,
                "document_id": citation.document_id,
                "filename": citation.filename,
                "page_number": citation.page_number,
                "chunk_index": citation.chunk_index,
            }
            for citation in generated.sources
        ],
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _response(record)


@router.get("/{draft_id}", response_model=ReplyDraftResponse)
def get_reply_draft(
    draft_id: str,
    db: Session = Depends(get_db),
) -> ReplyDraftResponse:
    """Retrieve a saved reply draft."""

    record = db.get(ReplyDraftRecord, draft_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Reply draft was not found.")
    return _response(record)


@router.patch("/{draft_id}", response_model=ReplyDraftResponse)
def edit_reply_draft(
    draft_id: str,
    payload: ReplyEditRequest,
    db: Session = Depends(get_db),
) -> ReplyDraftResponse:
    """Edit a reply and clear any previous approval."""

    record = db.get(ReplyDraftRecord, draft_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Reply draft was not found.")
    try:
        edited = ReplyDraftService.edit(_as_draft(record), payload.text)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    record.reply_text = edited.text
    record.status = "draft"
    record.approved_by = None
    record.approved_at = None
    db.commit()
    db.refresh(record)
    return _response(record)


@router.post("/{draft_id}/approve", response_model=ReplyDraftResponse)
def approve_reply_draft(
    draft_id: str,
    payload: ReplyApprovalRequest,
    db: Session = Depends(get_db),
) -> ReplyDraftResponse:
    """Record human approval; there is intentionally no send endpoint."""

    record = db.get(ReplyDraftRecord, draft_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Reply draft was not found.")
    approved = ReplyDraftService.approve(_as_draft(record), payload.approver)
    record.status = "approved"
    record.approved_by = approved.approved_by
    record.approved_at = approved.approved_at
    db.commit()
    db.refresh(record)
    return _response(record)

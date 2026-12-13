"""Grounded AI chat and source search endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from ai_engine.llm.base import LLMProviderError
from ai_engine.rag.embeddings import EmbeddingError
from ai_engine.rag.vector_store import VectorStoreError
from backend.dependencies.runtime import ApplicationRuntime, get_runtime
from backend.schemas.application import ChatRequest, ChatResponse, CitationRead

router = APIRouter(prefix="/ai", tags=["AI assistant"])


@router.post("/chat", response_model=ChatResponse)
def answer_question(
    payload: ChatRequest,
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> ChatResponse:
    """Answer from indexed evidence with validated document/page references."""

    try:
        services = runtime.rag_services()
        limit = payload.top_k or runtime.settings.top_k
        matches = services.retriever.retrieve(payload.question, top_k=limit)
        answer = services.pipeline.answer_with_matches(payload.question, matches)
    except (EmbeddingError, VectorStoreError, LLMProviderError) as error:
        raise HTTPException(
            status_code=503,
            detail="The AI knowledge service is currently unavailable.",
        ) from error
    citations = [
        CitationRead(
            source_id=citation.source_id,
            document_id=citation.document_id,
            filename=citation.filename,
            page_number=citation.page_number,
            chunk_index=citation.chunk_index,
            label=citation.label,
        )
        for citation in answer.citations
    ]
    return ChatResponse(
        answer=answer.answer,
        citations=citations,
        facts=list(answer.facts),
        assumptions=list(answer.assumptions),
        conflicts=list(answer.conflicts),
        insufficient_evidence=answer.insufficient_evidence,
    )

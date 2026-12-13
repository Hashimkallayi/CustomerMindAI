"""Knowledge-base document upload, listing, search and safe removal."""

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from ai_engine.rag.documents import DocumentProcessingError
from ai_engine.rag.embeddings import EmbeddingError
from ai_engine.rag.vector_store import VectorStoreError
from backend.dependencies.runtime import ApplicationRuntime, get_db, get_runtime
from backend.schemas.application import KnowledgeSearchResult
from backend.schemas.document import DocumentRead, DocumentStatus
from database.repositories.document_repository import DocumentRepository

router = APIRouter(prefix="/documents", tags=["knowledge base"])


@router.get("", response_model=list[DocumentRead])
def list_documents(
    status: DocumentStatus | None = None,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[DocumentRead]:
    """Return registered knowledge-base documents."""

    documents = DocumentRepository.list_all(
        db,
        limit=limit,
        offset=offset,
        status=status,
    )
    return [DocumentRead.model_validate(document) for document in documents]


@router.get("/search", response_model=list[KnowledgeSearchResult])
def search_documents(
    query: str = Query(min_length=1, max_length=2000),
    top_k: int = Query(default=5, ge=1, le=50),
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> list[KnowledgeSearchResult]:
    """Return retrieved document passages without generating an answer."""

    try:
        matches = runtime.rag_services().retriever.retrieve(query, top_k=top_k)
    except (EmbeddingError, VectorStoreError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return [
        KnowledgeSearchResult(
            document_id=match.chunk.document_id,
            filename=match.chunk.filename,
            page_number=match.chunk.page_number,
            chunk_index=match.chunk.chunk_index,
            text=match.chunk.text,
            score=match.score,
        )
        for match in matches
    ]


@router.post("/upload", response_model=DocumentRead, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> DocumentRead:
    """Validate, persist and index one PDF or DOCX within configured size limits."""

    max_bytes = runtime.settings.max_upload_size_bytes
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        await file.close()
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds the configured {max_bytes}-byte limit.",
        )
    if not file.filename:
        await file.close()
        raise HTTPException(status_code=422, detail="A filename is required.")

    try:
        result = runtime.rag_services().ingestion.ingest(
            db,
            file.filename,
            content,
        )
    except DocumentProcessingError as error:
        cause = error.__cause__
        status_code = (
            422 if cause is None or isinstance(cause, DocumentProcessingError) else 503
        )
        raise HTTPException(status_code=status_code, detail=str(error)) from error
    except (EmbeddingError, VectorStoreError) as error:
        raise HTTPException(
            status_code=503,
            detail="Document indexing service is unavailable.",
        ) from error
    finally:
        await file.close()
    return DocumentRead.model_validate(result.document)


@router.delete("/{document_id}", status_code=204)
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> None:
    """Remove indexed chunks before deleting document metadata."""

    document = DocumentRepository.get_by_id(db, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document was not found.")
    try:
        runtime.rag_services().vector_store.delete_document(document_id)
    except VectorStoreError as error:
        DocumentRepository.update_status(
            db,
            document_id,
            "failed",
            error_message="Vector cleanup failed; document metadata was retained.",
        )
        db.commit()
        raise HTTPException(
            status_code=503,
            detail="Document vectors could not be removed; metadata was retained.",
        ) from error
    DocumentRepository.delete(db, document)
    db.commit()

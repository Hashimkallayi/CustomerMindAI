"""Document ingestion orchestration across SQLite, embeddings, and Qdrant."""

from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from ai_engine.rag.documents import DocumentProcessingError, DocumentProcessor
from ai_engine.rag.embeddings import EmbeddingError, EmbeddingService
from ai_engine.rag.vector_store import (
    ChunkVectorStore,
    VectorStoreError,
    chunks_for_document,
)
from database.models import Document
from database.repositories.document_repository import DocumentRepository


@dataclass(frozen=True)
class IngestionResult:
    """Document ingestion result; duplicate documents are not re-indexed."""

    document: Document
    duplicate: bool


class DocumentIngestionService:
    """Persist document state and synchronize extracted chunks to Qdrant.

    The service commits lifecycle transitions so failures remain visible. Use a
    dedicated SQLAlchemy session because ingestion owns its commit boundaries.
    """

    def __init__(
        self,
        processor: DocumentProcessor,
        embeddings: EmbeddingService,
        vector_store: ChunkVectorStore,
    ) -> None:
        self.processor = processor
        self.embeddings = embeddings
        self.vector_store = vector_store

    def ingest(
        self, session: Session, filename: str, content: bytes
    ) -> IngestionResult:
        """Validate, persist, embed, and index one uploaded PDF or DOCX."""

        safe_name, file_type, content_hash = self.processor.validate_upload(
            filename, content
        )
        document = DocumentRepository.get_by_content_hash(session, content_hash)
        if document is not None and document.status != "failed":
            return IngestionResult(document=document, duplicate=True)

        if document is None:
            try:
                document = DocumentRepository.create(
                    session,
                    filename=safe_name,
                    file_type=file_type,
                    content_hash=content_hash,
                )
                session.commit()
            except IntegrityError:
                session.rollback()
                existing = DocumentRepository.get_by_content_hash(session, content_hash)
                if existing is None:
                    raise
                return IngestionResult(document=existing, duplicate=True)
        else:
            self.vector_store.delete_document(document.id)

        DocumentRepository.update_status(session, document.id, "processing")
        session.commit()

        try:
            processed = self.processor.process(filename, content)
            chunks = chunks_for_document(
                document.id,
                processed.filename,
                processed.file_type,
                processed.content_hash,
                processed.chunks,
            )
            vectors = self.embeddings.embed_documents([chunk.text for chunk in chunks])
            self.vector_store.upsert(chunks, vectors)
            DocumentRepository.update_status(
                session,
                document.id,
                "indexed",
                chunk_count=len(chunks),
            )
            session.commit()
        except (
            DocumentProcessingError,
            EmbeddingError,
            VectorStoreError,
            SQLAlchemyError,
        ) as error:
            cleanup_error = self._remove_partial_vectors(document.id)
            session.rollback()
            failed_document = DocumentRepository.get_by_id(session, document.id)
            if failed_document is not None:
                DocumentRepository.update_status(
                    session,
                    document.id,
                    "failed",
                    error_message=str(error)[:2000],
                )
                session.commit()
            if cleanup_error is not None:
                raise DocumentProcessingError(
                    "Document indexing failed and partial vector cleanup also failed."
                ) from cleanup_error
            raise DocumentProcessingError(
                "Document indexing failed; its failure status was recorded."
            ) from error

        session.refresh(document)
        return IngestionResult(document=document, duplicate=False)

    def _remove_partial_vectors(self, document_id: int) -> VectorStoreError | None:
        """Attempt vector cleanup and return any explicit storage failure."""

        try:
            self.vector_store.delete_document(document_id)
        except VectorStoreError as error:
            return error
        return None

"""Database operations for knowledge-base documents."""

from typing import ClassVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Document
from database.validation import (
    DOCUMENT_STATUSES,
    clean_required_text,
    normalize_choice,
    validate_pagination,
)


class DocumentRepository:
    """Encapsulate knowledge-base document operations."""

    VALID_STATUSES: ClassVar[frozenset[str]] = frozenset(DOCUMENT_STATUSES)

    @staticmethod
    def create(
        db: Session,
        filename: str,
        file_type: str,
        content_hash: str | None = None,
    ) -> Document:
        """Register a new knowledge-base document."""

        filename = clean_required_text(filename, "Filename", 255)
        file_type = clean_required_text(file_type, "File type", 30).lower()
        if content_hash is not None and (
            len(content_hash) != 64
            or any(character not in "0123456789abcdef" for character in content_hash)
        ):
            raise ValueError("Content hash must be a lowercase SHA-256 digest.")

        document = Document(
            filename=filename,
            file_type=file_type,
            content_hash=content_hash,
        )

        db.add(document)
        db.flush()
        return document

    @staticmethod
    def get_by_content_hash(db: Session, content_hash: str) -> Document | None:
        """Find a previously registered document by its SHA-256 digest."""

        statement = select(Document).where(Document.content_hash == content_hash)
        return db.scalar(statement)

    @staticmethod
    def get_by_id(db: Session, document_id: int) -> Document | None:
        """Retrieve a document by its ID."""

        return db.get(Document, document_id)

    @staticmethod
    def list_all(
        db: Session,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
    ) -> list[Document]:
        """List documents with optional status filtering."""

        validate_pagination(limit, offset)
        if status is not None:
            status = normalize_choice(status, "Status", DOCUMENT_STATUSES)

        statement = select(Document)

        if status:
            statement = statement.where(Document.status == status)

        statement = (
            statement.order_by(Document.uploaded_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )

        return list(db.scalars(statement).all())

    @staticmethod
    def update_status(
        db: Session,
        document_id: int,
        status: str,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> Document | None:
        """Update document processing status and results."""

        status = normalize_choice(status, "Status", DOCUMENT_STATUSES)

        if chunk_count is not None and (
            not isinstance(chunk_count, int) or chunk_count < 0
        ):
            raise ValueError("Chunk count cannot be negative.")

        document = db.get(Document, document_id)

        if document is None:
            return None

        document.status = status

        if chunk_count is not None:
            document.chunk_count = chunk_count

        document.error_message = error_message

        db.flush()
        return document

    @staticmethod
    def delete(db: Session, document: Document) -> None:
        """Delete a document record after its vector chunks have been removed."""

        db.delete(document)
        db.flush()

"""Persistent Qdrant storage for page-aware knowledge-base chunks."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from ai_engine.rag.documents import TextChunk
from backend.config import Settings, get_settings


class VectorStoreError(RuntimeError):
    """Raised when persistent vector operations fail."""


@dataclass(frozen=True)
class DocumentChunk:
    """A source-linked text chunk stored in the vector database."""

    document_id: int
    filename: str
    file_type: str
    content_hash: str
    chunk_index: int
    page_number: int | None
    text: str

    @property
    def point_id(self) -> str:
        """Return a stable Qdrant UUID for retry-safe document indexing."""

        return str(
            uuid5(
                NAMESPACE_URL,
                "customermind:"
                f"{self.document_id}:{self.content_hash}:{self.chunk_index}",
            )
        )


@dataclass(frozen=True)
class VectorMatch:
    """A vector result and its cosine similarity score."""

    chunk: DocumentChunk
    score: float


class ChunkVectorStore(Protocol):
    """Storage interface consumed by ingestion and retrieval services."""

    def upsert(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> None: ...

    def search(self, vector: list[float], limit: int) -> list[VectorMatch]: ...

    def list_chunks(self) -> list[DocumentChunk]: ...

    def delete_document(self, document_id: int) -> None: ...


class QdrantVectorStore:
    """Qdrant local or server-backed implementation of chunk storage."""

    def __init__(
        self,
        dimensions: int,
        *,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        if dimensions < 1:
            raise ValueError("Vector dimension must be positive.")
        self.settings = settings or get_settings()
        self.dimensions = dimensions
        self.collection_name = self.settings.qdrant_collection

        try:
            if client is not None:
                self.client = client
            elif self.settings.qdrant_mode == "local":
                path = Path(self.settings.qdrant_path)
                path.mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=str(path))
            else:
                if not self.settings.qdrant_url:
                    raise ValueError("QDRANT_URL is required in Qdrant server mode.")
                api_key = (
                    self.settings.qdrant_api_key.get_secret_value()
                    if self.settings.qdrant_api_key
                    else None
                )
                self.client = QdrantClient(
                    url=self.settings.qdrant_url,
                    api_key=api_key,
                )
            self._ensure_collection()
        except Exception as error:
            if isinstance(error, (ValueError, VectorStoreError)):
                raise
            raise VectorStoreError("Could not initialize Qdrant storage.") from error

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.dimensions,
                    distance=Distance.COSINE,
                ),
            )
            return

        collection = self.client.get_collection(self.collection_name)
        configured_vectors = collection.config.params.vectors
        vector_size = getattr(configured_vectors, "size", None)
        if vector_size != self.dimensions:
            raise VectorStoreError(
                f"Qdrant collection dimension {vector_size} does not match "
                f"embedding dimension {self.dimensions}."
            )

    def upsert(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> None:
        """Insert or replace source-linked chunks and their vectors."""

        if len(chunks) != len(vectors):
            raise ValueError("Each document chunk must have exactly one embedding.")
        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self.dimensions:
                raise ValueError(
                    "Embedding dimension does not match Qdrant collection."
                )
            points.append(
                PointStruct(
                    id=chunk.point_id,
                    vector=vector,
                    payload={
                        "document_id": chunk.document_id,
                        "filename": chunk.filename,
                        "file_type": chunk.file_type,
                        "content_hash": chunk.content_hash,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "text": chunk.text,
                    },
                )
            )
        if not points:
            return
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as error:
            raise VectorStoreError("Could not persist document vectors.") from error

    def search(self, vector: list[float], limit: int) -> list[VectorMatch]:
        """Return the nearest source-linked chunks."""

        if limit < 1:
            raise ValueError("Search limit must be positive.")
        if len(vector) != self.dimensions:
            raise ValueError("Query vector dimension does not match Qdrant collection.")
        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                limit=limit,
                with_payload=True,
            )
            return [
                VectorMatch(
                    chunk=_chunk_from_payload(point.payload),
                    score=float(point.score),
                )
                for point in response.points
                if point.payload is not None
            ]
        except Exception as error:
            raise VectorStoreError("Qdrant vector search failed.") from error

    def list_chunks(self) -> list[DocumentChunk]:
        """Return stored chunks for local BM25 keyword retrieval."""

        chunks: list[DocumentChunk] = []
        offset = None
        try:
            while True:
                records, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                chunks.extend(
                    _chunk_from_payload(record.payload)
                    for record in records
                    if record.payload is not None
                )
                if offset is None:
                    break
        except Exception as error:
            raise VectorStoreError("Could not read chunks from Qdrant.") from error
        return chunks

    def delete_document(self, document_id: int) -> None:
        """Remove every indexed chunk belonging to one document."""

        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="document_id",
                                match=MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as error:
            raise VectorStoreError("Could not remove document vectors.") from error

    def close(self) -> None:
        """Close the Qdrant client and release local storage locks."""

        self.client.close()


def chunks_for_document(
    document_id: int,
    filename: str,
    file_type: str,
    content_hash: str,
    chunks: tuple[TextChunk, ...],
) -> list[DocumentChunk]:
    """Attach persisted document metadata to extracted text chunks."""

    return [
        DocumentChunk(
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            content_hash=content_hash,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            text=chunk.text,
        )
        for chunk in chunks
    ]


def _chunk_from_payload(payload: dict[str, object]) -> DocumentChunk:
    """Validate persisted payload fields before they enter retrieval."""

    try:
        page_number = payload.get("page_number")
        return DocumentChunk(
            document_id=int(payload["document_id"]),
            filename=str(payload["filename"]),
            file_type=str(payload["file_type"]),
            content_hash=str(payload["content_hash"]),
            chunk_index=int(payload["chunk_index"]),
            page_number=int(page_number) if page_number is not None else None,
            text=str(payload["text"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise VectorStoreError("Qdrant returned malformed chunk metadata.") from error

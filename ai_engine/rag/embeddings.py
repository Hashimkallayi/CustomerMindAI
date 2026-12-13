"""Batch text embedding service backed by FastEmbed."""

from collections.abc import Sequence
from typing import Protocol


class EmbeddingError(RuntimeError):
    """Raised when an embedding model cannot produce a valid vector."""


class EmbeddingService(Protocol):
    """Interface implemented by document and query embedding backends."""

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class FastEmbedEmbeddingService:
    """Reusable FastEmbed model wrapper with bounded embedding batches."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Embedding model name cannot be empty.")
        if batch_size < 1:
            raise ValueError("Embedding batch size must be positive.")

        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise EmbeddingError(
                "FastEmbed is not installed; install qdrant-client[fastembed]."
            ) from error

        model_info = next(
            (
                item
                for item in TextEmbedding.list_supported_models()
                if item["model"] == model_name
            ),
            None,
        )
        if model_info is None:
            raise ValueError(f"FastEmbed does not support model {model_name!r}.")

        self.model_name = model_name
        self.batch_size = batch_size
        self.dimensions = int(model_info["dim"])
        try:
            self._model = TextEmbedding(model_name=model_name, lazy_load=True)
        except Exception as error:
            raise EmbeddingError(
                f"Could not initialize embedding model {model_name!r}."
            ) from error

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed documents in batches to bound memory and inference load."""

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Document texts must be non-empty strings.")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            try:
                vectors.extend(
                    vector.astype(float).tolist()
                    for vector in self._model.embed(batch, batch_size=self.batch_size)
                )
            except Exception as error:
                raise EmbeddingError("FastEmbed document embedding failed.") from error

        if any(len(vector) != self.dimensions for vector in vectors):
            raise EmbeddingError(
                "FastEmbed returned a vector with an invalid dimension."
            )
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed one query using FastEmbed's query-specific encoding."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        try:
            vector = next(self._model.query_embed(query.strip()))
            result = vector.astype(float).tolist()
        except Exception as error:
            raise EmbeddingError("FastEmbed query embedding failed.") from error
        if len(result) != self.dimensions:
            raise EmbeddingError(
                "FastEmbed returned a query vector with invalid dimensions."
            )
        return result

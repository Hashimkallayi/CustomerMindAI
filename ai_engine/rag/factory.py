"""Composition root for configurable RAG and document-ingestion services."""

from dataclasses import dataclass

from ai_engine.llm.base import LLMProvider
from ai_engine.llm.factory import create_llm_provider
from ai_engine.rag.documents import DocumentProcessor
from ai_engine.rag.embeddings import FastEmbedEmbeddingService
from ai_engine.rag.ingestion import DocumentIngestionService
from ai_engine.rag.pipeline import RAGPipeline
from ai_engine.rag.retrieval import HybridRetriever
from ai_engine.rag.vector_store import QdrantVectorStore
from backend.config import Settings, get_settings


@dataclass
class RAGServices:
    """Shared application services with explicit local-resource cleanup."""

    embeddings: FastEmbedEmbeddingService
    vector_store: QdrantVectorStore
    retriever: HybridRetriever
    llm_provider: LLMProvider
    pipeline: RAGPipeline
    ingestion: DocumentIngestionService

    def close(self) -> None:
        """Close vector storage and the provider's HTTP client."""

        try:
            self.vector_store.close()
        finally:
            self.llm_provider.close()


def create_rag_services(settings: Settings | None = None) -> RAGServices:
    """Build the embedding, storage, retrieval, generation, and ingest stack."""

    configuration = settings or get_settings()
    llm_provider = create_llm_provider(configuration)
    try:
        embeddings = FastEmbedEmbeddingService(
            model_name=configuration.embedding_model,
            batch_size=configuration.embedding_batch_size,
        )
        vector_store = QdrantVectorStore(
            embeddings.dimensions,
            settings=configuration,
        )
    except Exception:
        llm_provider.close()
        raise
    retriever = HybridRetriever(
        embeddings,
        vector_store,
        settings=configuration,
    )
    processor = DocumentProcessor(
        max_upload_size_bytes=configuration.max_upload_size_bytes,
        max_document_pages=configuration.max_document_pages,
        max_docx_uncompressed_bytes=configuration.max_docx_uncompressed_bytes,
        max_extracted_text_chars=configuration.max_extracted_text_chars,
        chunk_size_chars=configuration.chunk_size_chars,
        chunk_overlap_chars=configuration.chunk_overlap_chars,
    )
    return RAGServices(
        embeddings=embeddings,
        vector_store=vector_store,
        retriever=retriever,
        llm_provider=llm_provider,
        pipeline=RAGPipeline(
            retriever,
            llm_provider,
            max_context_chars=configuration.max_context_chars,
        ),
        ingestion=DocumentIngestionService(
            processor,
            embeddings,
            vector_store,
        ),
    )

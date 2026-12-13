"""Offline integration tests for Qdrant, hybrid retrieval, RAG, and ingestion."""

import json
import re
from hashlib import sha256
from io import BytesIO
from math import sqrt
from types import SimpleNamespace

import pytest
from docx import Document as WordDocument

from ai_engine.evaluation import (
    evaluate_rag,
    evaluate_retrieval,
    load_evaluation_dataset,
)
from ai_engine.rag.documents import DocumentProcessingError, DocumentProcessor
from ai_engine.rag.embeddings import EmbeddingError
from ai_engine.rag.ingestion import DocumentIngestionService
from ai_engine.rag.pipeline import CitationValidationError, RAGPipeline
from ai_engine.rag.retrieval import HybridRetriever, RankedChunk
from ai_engine.rag.vector_store import (
    DocumentChunk,
    QdrantVectorStore,
    VectorMatch,
)
from backend.config import Settings
from database.models import Document

_CORPUS = (
    DocumentChunk(
        document_id=1,
        filename="returns_policy.pdf",
        file_type="pdf",
        content_hash="1" * 64,
        chunk_index=0,
        page_number=2,
        text=(
            "Eligible subscriptions have a 30-day money-back refund window "
            "from the purchase date. Contact billing to request a refund."
        ),
    ),
    DocumentChunk(
        document_id=2,
        filename="account_access.docx",
        file_type="docx",
        content_hash="2" * 64,
        chunk_index=0,
        page_number=None,
        text=(
            "To reset a password, choose Forgot password on the sign-in page "
            "and follow the emailed instructions."
        ),
    ),
    DocumentChunk(
        document_id=3,
        filename="billing_guide.pdf",
        file_type="pdf",
        content_hash="3" * 64,
        chunk_index=0,
        page_number=3,
        text=(
            "Monthly subscription invoices are issued on the first calendar "
            "day of each month."
        ),
    ),
    DocumentChunk(
        document_id=4,
        filename="shipping_faq.pdf",
        file_type="pdf",
        content_hash="4" * 64,
        chunk_index=0,
        page_number=1,
        text=(
            "Check shipment status and estimated delivery using the tracking "
            "link in the shipping confirmation email."
        ),
    ),
)


class HashEmbeddings:
    """Small deterministic embedder for offline retrieval integration tests."""

    dimensions = 128

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, query):
        return self._embed(query)

    def _embed(self, text):
        vector = [0.0] * self.dimensions
        for token in set(re.findall(r"[a-z0-9]+", text.casefold())):
            digest = sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:2], "big") % self.dimensions
            vector[index] += 1.0
        magnitude = sqrt(sum(value * value for value in vector)) or 1.0
        return [value / magnitude for value in vector]


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = 0
        self.prompts = []

    def complete(self, system_prompt, user_prompt):
        self.calls += 1
        self.prompts.append((system_prompt, user_prompt))
        return self.response

    def health_check(self):
        return SimpleNamespace(available=True, detail="fake provider")


@pytest.fixture
def indexed_knowledge(tmp_path):
    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "vectors",
        qdrant_collection="rag_integration",
        top_k=4,
        min_dense_score=0.35,
    )
    embeddings = HashEmbeddings()
    vector_store = QdrantVectorStore(embeddings.dimensions, settings=settings)
    vector_store.upsert(
        list(_CORPUS),
        embeddings.embed_documents([chunk.text for chunk in _CORPUS]),
    )
    retriever = HybridRetriever(embeddings, vector_store, settings=settings)
    try:
        yield settings, embeddings, vector_store, retriever
    finally:
        vector_store.close()


def _docx_bytes(text="Support specialists respond within one business day."):
    document = WordDocument()
    document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_hybrid_retrieval_and_evaluation_dataset(indexed_knowledge):
    _, _, _, retriever = indexed_knowledge
    expected = {
        "How long is the money-back refund window?": "returns_policy.pdf",
        "How can a customer reset an account password?": "account_access.docx",
        "On what day are monthly invoices issued?": "billing_guide.pdf",
        "Where can a customer check the status of a shipment?": "shipping_faq.pdf",
    }

    for question, expected_document in expected.items():
        results = retriever.retrieve(question, top_k=4)
        assert results
        assert results[0].chunk.filename == expected_document

    dataset = load_evaluation_dataset()
    report = evaluate_retrieval(retriever, dataset, top_k=4)
    assert report.question_count == 4
    assert report.recall_at_k == 1.0
    assert report.top_one_source_accuracy == 1.0
    assert report.mean_reciprocal_rank == 1.0


def test_rag_evaluation_reports_independent_quality_metrics(indexed_knowledge):
    _, _, _, retriever = indexed_knowledge
    expected_answers = {
        "How long is the money-back refund window?": (
            "Eligible subscriptions have a 30-day money-back refund window "
            "from the purchase date."
        ),
        "How can a customer reset an account password?": (
            "Choose Forgot password on the sign-in page and follow the emailed instructions."
        ),
        "On what day are monthly invoices issued?": (
            "Monthly subscription invoices are issued on the first calendar day of each month."
        ),
        "Where can a customer check the status of a shipment?": (
            "Use the tracking link in the shipping confirmation email to check shipment "
            "status and estimated delivery."
        ),
    }

    class ReferenceAnswerProvider:
        def complete(self, system_prompt, user_prompt):
            question = user_prompt.split("Question:\n", 1)[1].split("\n\nEvidence:", 1)[
                0
            ]
            answer = expected_answers[question]
            return json.dumps(
                {
                    "answer": answer,
                    "cited_sources": ["S1"],
                    "facts": [answer],
                    "assumptions": [],
                    "conflicts": [],
                    "insufficient_evidence": False,
                }
            )

        def health_check(self):
            return SimpleNamespace(available=True, detail="reference provider")

        def close(self):
            return None

    report = evaluate_rag(
        RAGPipeline(retriever, ReferenceAnswerProvider()),
        load_evaluation_dataset(),
        top_k=4,
    )

    assert report.question_count == 4
    assert report.metrics.retrieval_recall == 1.0
    assert report.metrics.retrieval_precision > 0
    assert report.metrics.answer_relevance > 0.8
    assert report.metrics.faithfulness > 0.8
    assert report.metrics.citation_correctness == 1.0
    assert report.metrics.context_relevance > 0
    assert not hasattr(report, "accuracy")


def test_retrieval_filters_low_similarity_nonmatching_chunks(indexed_knowledge):
    _, _, vector_store, _ = indexed_knowledge

    class LowScoreStore:
        def list_chunks(self):
            return [_CORPUS[0]]

        def search(self, vector, limit):
            return [VectorMatch(_CORPUS[0], score=0.05)]

    settings = Settings(_env_file=None, min_dense_score=0.35, top_k=3)
    retriever = HybridRetriever(HashEmbeddings(), LowScoreStore(), settings=settings)
    assert retriever.retrieve("volcano meteor astronomy", top_k=3) == []
    assert vector_store.list_chunks()


def test_rag_answer_cites_only_verified_document_and_page(indexed_knowledge):
    _, _, _, retriever = indexed_knowledge
    llm = FakeLLM(
        '{"answer":"The refund window is 30 days.",'
        '"cited_sources":["S1"],'
        '"facts":["Eligible subscriptions have a 30-day window."],'
        '"assumptions":[],"conflicts":[],"insufficient_evidence":false}'
    )
    answer = RAGPipeline(retriever, llm).answer(
        "How long is the money-back refund window?"
    )

    assert answer.answer == "The refund window is 30 days."
    assert answer.facts == ("Eligible subscriptions have a 30-day window.",)
    assert answer.citations[0].label == "returns_policy.pdf, p. 2"
    assert "[S1] returns_policy.pdf (page 2;" in llm.prompts[0][1]


def test_rag_rejects_invented_citations(indexed_knowledge):
    _, _, _, retriever = indexed_knowledge
    llm = FakeLLM(
        '{"answer":"A fictional policy applies.",'
        '"cited_sources":["S999"],"facts":["Claim"],"assumptions":[],'
        '"conflicts":[],"insufficient_evidence":false}'
    )
    with pytest.raises(CitationValidationError, match="not present"):
        RAGPipeline(retriever, llm).answer("How long is the money-back refund window?")


def test_rag_returns_insufficient_answer_without_evidence_or_citation():
    class EmptyRetriever:
        def retrieve(self, question):
            return []

    llm = FakeLLM("{}")
    answer = RAGPipeline(EmptyRetriever(), llm).answer("Unindexed question?")
    assert answer.insufficient_evidence
    assert not answer.citations
    assert llm.calls == 0


def test_rag_discards_uncited_generated_claims(indexed_knowledge):
    _, _, _, retriever = indexed_knowledge
    llm = FakeLLM(
        '{"answer":"The refund lasts 900 days.",'
        '"cited_sources":[],"facts":["900 days"],"assumptions":[],'
        '"conflicts":[],"insufficient_evidence":false}'
    )
    answer = RAGPipeline(retriever, llm).answer(
        "How long is the money-back refund window?"
    )
    assert answer.insufficient_evidence
    assert not answer.citations
    assert "900 days" not in answer.answer


def test_rag_exposes_conflicts_with_both_verified_sources():
    llm = FakeLLM(
        '{"answer":"The sources disagree about the refund period.",'
        '"cited_sources":["S1","S2"],"facts":[], "assumptions":[],'
        '"conflicts":["One source says 30 days; another says 14 days."],'
        '"insufficient_evidence":true}'
    )

    class ConflictRetriever:
        def retrieve(self, question):
            return [
                RankedChunk(_CORPUS[0], 0.04, 0.7, 1.0),
                RankedChunk(
                    DocumentChunk(
                        document_id=5,
                        filename="legacy_returns.pdf",
                        file_type="pdf",
                        content_hash="5" * 64,
                        chunk_index=0,
                        page_number=4,
                        text="A legacy returns note specifies a 14-day refund period.",
                    ),
                    0.03,
                    0.6,
                    0.8,
                ),
            ]

    answer = RAGPipeline(ConflictRetriever(), llm).answer("What is the refund period?")
    assert answer.insufficient_evidence
    assert [citation.filename for citation in answer.citations] == [
        "returns_policy.pdf",
        "legacy_returns.pdf",
    ]
    assert len(answer.conflicts) == 1


def test_local_qdrant_vectors_survive_client_reopen(tmp_path):
    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "persistent-vectors",
        qdrant_collection="persistent_test",
    )
    embeddings = HashEmbeddings()
    first_store = QdrantVectorStore(embeddings.dimensions, settings=settings)
    first_store.upsert(
        [_CORPUS[0]],
        embeddings.embed_documents([_CORPUS[0].text]),
    )
    first_store.close()

    reopened_store = QdrantVectorStore(embeddings.dimensions, settings=settings)
    try:
        assert reopened_store.list_chunks()[0].filename == "returns_policy.pdf"
    finally:
        reopened_store.close()


def test_document_ingestion_deduplicates_content_and_tracks_metadata(
    indexed_knowledge, db_session
):
    _, embeddings, vector_store, _ = indexed_knowledge
    processor = DocumentProcessor(chunk_size_chars=200, chunk_overlap_chars=30)
    ingestion = DocumentIngestionService(processor, embeddings, vector_store)
    content = _docx_bytes(
        "A customer may reset a password using the account recovery link."
    )
    original_count = len(vector_store.list_chunks())

    result = ingestion.ingest(db_session, r"C:\incoming\account.docx", content)
    assert result.document.status == "indexed"
    assert result.document.file_type == "docx"
    assert result.document.content_hash
    assert result.document.chunk_count > 0

    duplicate = ingestion.ingest(db_session, "renamed-copy.docx", content)
    assert duplicate.duplicate
    assert duplicate.document.id == result.document.id
    assert (
        len(vector_store.list_chunks()) == original_count + result.document.chunk_count
    )
    assert db_session.query(Document).count() == 1


def test_ingestion_records_failed_processing_and_surfaces_error(
    indexed_knowledge, db_session
):
    _, _, vector_store, _ = indexed_knowledge

    class FailingEmbeddings:
        dimensions = HashEmbeddings.dimensions

        def embed_documents(self, texts):
            raise EmbeddingError("test model failure")

        def embed_query(self, query):
            raise EmbeddingError("not used")

    ingestion = DocumentIngestionService(
        DocumentProcessor(),
        FailingEmbeddings(),
        vector_store,
    )
    content = _docx_bytes()
    from hashlib import sha256

    content_hash = sha256(content).hexdigest()
    with pytest.raises(DocumentProcessingError, match="failure status was recorded"):
        ingestion.ingest(db_session, "failed.docx", content)

    document = db_session.query(Document).filter_by(content_hash=content_hash).one()
    assert document.status == "failed"
    assert "model failure" in document.error_message

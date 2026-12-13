"""Contract and persistence checks for the Stage 4 FastAPI application."""

import json
import re
from hashlib import sha256
from io import BytesIO
from math import sqrt

import pytest
from docx import Document as WordDocument
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ai_engine.rag.documents import DocumentProcessor
from ai_engine.rag.ingestion import DocumentIngestionService
from ai_engine.rag.pipeline import RAGPipeline
from ai_engine.rag.retrieval import HybridRetriever
from ai_engine.rag.vector_store import QdrantVectorStore
from backend.config import Settings
from backend.main import create_app
from database.models import Document, ReplyDraftRecord

_API_TEST_TOKEN = "test-api-access-token-for-integration"


class _FakeVectorStore:
    """Track vector cleanup without constructing a real embedding model."""

    def __init__(self) -> None:
        self.deleted_documents: list[int] = []

    def delete_document(self, document_id: int) -> None:
        self.deleted_documents.append(document_id)


class _FakeRAGServices:
    """Minimal lazy runtime needed by safe document-removal tests."""

    def __init__(self) -> None:
        self.vector_store = _FakeVectorStore()

    def close(self) -> None:
        return None


class _DeterministicEmbeddings:
    """Local deterministic vectors for the full API workflow test."""

    dimensions = 128

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in set(re.findall(r"[a-z0-9]+", text.casefold())):
            digest = sha256(token.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:2], "big") % self.dimensions] += 1
        magnitude = sqrt(sum(value * value for value in vector)) or 1
        return [value / magnitude for value in vector]


class _GroundedTestProvider:
    """Deterministic provider that cites the first supplied evidence chunk."""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if "Return exactly one JSON object" in system_prompt:
            return json.dumps(
                {
                    "answer": (
                        "The uploaded guide describes a 30-day refund request window."
                    ),
                    "cited_sources": ["S1"],
                    "facts": ["The guide describes a 30-day refund request window."],
                    "assumptions": [],
                    "conflicts": [],
                    "insufficient_evidence": False,
                }
            )
        return (
            "Thanks for reaching out. The uploaded guide describes a 30-day "
            "refund request window. An agent can review your request."
        )

    def close(self) -> None:
        return None


class _WorkflowRAGServices:
    """Real ingestion, Qdrant, retrieval and pipeline with local test doubles."""

    def __init__(self, settings: Settings) -> None:
        self.embeddings = _DeterministicEmbeddings()
        self.vector_store = QdrantVectorStore(
            self.embeddings.dimensions,
            settings=settings,
        )
        self.retriever = HybridRetriever(
            self.embeddings,
            self.vector_store,
            settings=settings,
        )
        self.llm_provider = _GroundedTestProvider()
        self.pipeline = RAGPipeline(self.retriever, self.llm_provider)
        self.ingestion = DocumentIngestionService(
            DocumentProcessor(),
            self.embeddings,
            self.vector_store,
        )
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self.vector_store.close()
        self.llm_provider.close()
        self._closed = True


@pytest.fixture
def api_client():
    """Run the app against the isolated SQLite fixture database."""

    database_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(database_engine, "connect")
    def enable_foreign_keys(connection, _record) -> None:
        cursor = connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    session_factory = sessionmaker(
        bind=database_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    services = _FakeRAGServices()
    app = create_app(
        settings=Settings(
            _env_file=None,
            app_env="test",
            api_access_token=_API_TEST_TOKEN,
            database_url="sqlite:///:memory:",
            groq_api_key="test-key-never-returned",
        ),
        database_engine=database_engine,
        database_session_factory=session_factory,
        rag_factory=lambda _settings: services,
    )
    try:
        with TestClient(
            app,
            headers={"Authorization": f"Bearer {_API_TEST_TOKEN}"},
        ) as client:
            yield client, services, session_factory
    finally:
        database_engine.dispose()


def _create_ticket(client: TestClient) -> tuple[int, int]:
    """Create one customer and ticket through the public HTTP contract."""

    customer_response = client.post(
        "/api/customers",
        json={
            "name": "Avery Example",
            "email": "avery@example.test",
            "company": "Example Studio",
        },
    )
    assert customer_response.status_code == 201
    customer_id = customer_response.json()["id"]
    ticket_response = client.post(
        "/api/tickets",
        json={
            "customer_id": customer_id,
            "subject": "Unable to update billing details",
            "description": "The save button fails when I update my billing details.",
        },
    )
    assert ticket_response.status_code == 201
    return customer_id, ticket_response.json()["id"]


def test_ticket_and_conversation_api_preserve_manual_override(api_client) -> None:
    client, _services, _session_factory = api_client
    _customer_id, ticket_id = _create_ticket(client)

    conversation = client.post(
        "/api/conversations",
        json={
            "ticket_id": ticket_id,
            "sender_type": "customer",
            "message": "I still need help updating the payment method.",
        },
    )
    assert conversation.status_code == 201
    override = client.put(
        f"/api/tickets/{ticket_id}/overrides",
        json={
            "field_name": "category",
            "value": "billing",
            "enabled": True,
        },
    )
    assert override.status_code == 200
    detail = client.get(f"/api/tickets/{ticket_id}")
    assert detail.status_code == 200
    assert detail.json()["category"] == "billing"
    assert detail.json()["category_is_manual"] is True
    assert detail.json()["conversations"][0]["message"].startswith("I still need help")
    assert detail.json()["is_synthetic"] is True


def test_api_validation_and_settings_never_expose_secret(api_client) -> None:
    client, _services, _session_factory = api_client
    invalid = client.post(
        "/api/customers",
        json={"name": " ", "email": "not-an-email"},
    )
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"
    assert invalid.json()["error"]["details"]

    settings_response = client.get("/api/settings")
    assert settings_response.status_code == 200
    assert settings_response.json()["groq_api_key_configured"] is True
    assert "test-key-never-returned" not in settings_response.text
    assert _API_TEST_TOKEN not in settings_response.text


def test_api_requires_token_for_data_and_keeps_health_public(api_client) -> None:
    client, _services, _session_factory = api_client

    health = client.get("/api/health", headers={"Authorization": ""})
    assert health.status_code == 200

    missing_token = client.get("/api/customers", headers={"Authorization": ""})
    assert missing_token.status_code == 401
    assert missing_token.headers["www-authenticate"] == "Bearer"

    invalid_token = client.get(
        "/api/customers",
        headers={"Authorization": "Bearer invalid-token"},
    )
    assert invalid_token.status_code == 401

    authorized = client.get("/api/customers")
    assert authorized.status_code == 200

    client.app.state.runtime.settings.api_access_token = None
    unconfigured = client.get("/api/customers")
    assert unconfigured.status_code == 503


def test_reply_approval_is_persisted_and_edit_revokes_it(api_client) -> None:
    client, _services, session_factory = api_client
    _customer_id, ticket_id = _create_ticket(client)
    with session_factory() as session:
        draft = ReplyDraftRecord(
            ticket_id=ticket_id,
            reply_text="We can help update your billing information.",
            tone="professional",
            sources=[],
        )
        session.add(draft)
        session.commit()
        draft_id = draft.id

    approved = client.post(
        f"/api/replies/{draft_id}/approve",
        json={"approver": "Support Agent"},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert approved.json()["approved_by"] == "Support Agent"

    edited = client.patch(
        f"/api/replies/{draft_id}",
        json={"text": "Please update your payment details from account settings."},
    )
    assert edited.status_code == 200
    assert edited.json()["status"] == "draft"
    assert edited.json()["approved_by"] is None
    assert edited.json()["approved_at"] is None
    assert edited.json()["requires_human_approval"] is True


def test_document_removal_cleans_vectors_before_metadata(api_client) -> None:
    client, services, session_factory = api_client
    with session_factory() as session:
        document = Document(
            filename="billing-guide.pdf",
            file_type="pdf",
            status="indexed",
            chunk_count=1,
            content_hash="a" * 64,
        )
        session.add(document)
        session.commit()
        document_id = document.id

    response = client.delete(f"/api/documents/{document_id}")
    assert response.status_code == 204
    assert services.vector_store.deleted_documents == [document_id]
    with session_factory() as session:
        assert session.get(Document, document_id) is None


def test_end_to_end_support_workflow_with_local_test_models(
    tmp_path,
) -> None:
    """Exercise upload, retrieval/citations, ticket, reply and evaluation APIs."""

    database_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(database_engine, "connect")
    def enable_foreign_keys(connection, _record) -> None:
        cursor = connection.cursor()
        try:
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    session_factory = sessionmaker(
        bind=database_engine,
        autoflush=False,
        expire_on_commit=False,
    )
    services: list[_WorkflowRAGServices] = []

    def create_services(settings: Settings) -> _WorkflowRAGServices:
        service = _WorkflowRAGServices(settings)
        services.append(service)
        return service

    settings = Settings(
        _env_file=None,
        app_env="test",
        api_access_token=_API_TEST_TOKEN,
        database_url="sqlite:///:memory:",
        qdrant_path=tmp_path / "workflow-vectors",
        qdrant_collection="api_workflow",
    )
    app = create_app(
        settings=settings,
        database_engine=database_engine,
        database_session_factory=session_factory,
        rag_factory=create_services,
    )

    document = WordDocument()
    document.add_paragraph(
        "Eligible subscriptions have a 30-day refund request window from the "
        "purchase date. Contact billing to request a refund."
    )
    document_buffer = BytesIO()
    document.save(document_buffer)
    document_bytes = document_buffer.getvalue()

    try:
        with TestClient(
            app,
            headers={"Authorization": f"Bearer {_API_TEST_TOKEN}"},
        ) as client:
            uploaded = client.post(
                "/api/documents/upload",
                files={
                    "file": (
                        "refund_guide.docx",
                        document_bytes,
                        (
                            "application/vnd.openxmlformats-officedocument."
                            "wordprocessingml.document"
                        ),
                    )
                },
            )
            assert uploaded.status_code == 201
            assert uploaded.json()["status"] == "indexed"
            assert uploaded.json()["chunk_count"] > 0

            chat = client.post(
                "/api/ai/chat",
                json={"question": "What is the refund request window?"},
            )
            assert chat.status_code == 200
            assert chat.json()["citations"][0]["filename"] == "refund_guide.docx"
            assert chat.json()["citations"][0]["page_number"] is None
            assert chat.json()["insufficient_evidence"] is False

            _customer_id, ticket_id = _create_ticket(client)
            analysis = client.post(f"/api/tickets/{ticket_id}/analysis")
            assert analysis.status_code == 200
            assert analysis.json()["prediction"]["category"]
            assert analysis.json()["prediction"]["sentiment"]
            assert analysis.json()["prediction"]["priority"]

            conversation = client.post(
                "/api/conversations",
                json={
                    "ticket_id": ticket_id,
                    "sender_type": "customer",
                    "message": "I purchased this last week and need a refund.",
                },
            )
            assert conversation.status_code == 201

            draft = client.post(
                "/api/replies",
                json={"ticket_id": ticket_id, "tone": "empathetic"},
            )
            assert draft.status_code == 201
            assert draft.json()["sources"][0]["filename"] == "refund_guide.docx"
            edited = client.patch(
                f"/api/replies/{draft.json()['id']}",
                json={
                    "text": "I understand your concern. The guide states a 30-day "
                    "refund request window; an agent can review your request."
                },
            )
            assert edited.status_code == 200
            assert edited.json()["status"] == "draft"

            approved = client.post(
                f"/api/replies/{draft.json()['id']}/approve",
                json={"approver": "QA Support Agent"},
            )
            assert approved.status_code == 200
            assert approved.json()["status"] == "approved"

            analytics = client.get("/api/analytics", params={"days": 90})
            assert analytics.status_code == 200
            assert analytics.json()["observed"]["total_tickets"] == 1

            evaluation = client.post(
                "/api/evaluations/run",
                json={"top_k": 5},
            )
            assert evaluation.status_code == 201
            assert evaluation.json()["cases"]
            assert set(evaluation.json()["metrics"]) == {
                "retrieval_precision",
                "retrieval_recall",
                "answer_relevance",
                "faithfulness",
                "citation_correctness",
                "context_relevance",
            }
    finally:
        for service in services:
            service.close()
        database_engine.dispose()

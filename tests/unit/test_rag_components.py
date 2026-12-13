"""Unit tests for safe document extraction, chunking, and provider clients."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from docx import Document as WordDocument
from groq import APIConnectionError

from ai_engine.llm.base import (
    LLMConfigurationError,
    LLMProviderError,
)
from ai_engine.llm.factory import create_llm_provider
from ai_engine.llm.groq_provider import GroqLLMProvider
from ai_engine.llm.ollama_provider import OllamaLLMProvider
from ai_engine.rag.documents import (
    DocumentProcessingError,
    DocumentProcessor,
    chunk_text,
    sanitize_upload_filename,
)
from ai_engine.rag.embeddings import FastEmbedEmbeddingService
from backend.config import Settings


def test_debug_defaults_off_and_cannot_be_enabled_outside_development():
    assert Settings(_env_file=None).debug is False

    with pytest.raises(ValueError, match="Debug mode must be disabled"):
        Settings(_env_file=None, app_env="production", debug=True)


def _docx_bytes(
    text: str = "The support team responds within one business day.",
) -> bytes:
    document = WordDocument()
    document.add_paragraph(text)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_docx_processing_sanitizes_filename_and_keeps_source_metadata():
    processor = DocumentProcessor(chunk_size_chars=200, chunk_overlap_chars=30)
    result = processor.process(r"..\..\private\support-policy.docx", _docx_bytes())

    assert result.filename == "support-policy.docx"
    assert result.file_type == "docx"
    assert len(result.content_hash) == 64
    assert result.pages[0].page_number is None
    assert result.chunks[0].page_number is None
    assert "one business day" in result.chunks[0].text


def test_pdf_processing_preserves_page_numbers():
    processor = DocumentProcessor()
    fake_reader = SimpleNamespace(
        is_encrypted=False,
        pages=[
            SimpleNamespace(extract_text=lambda: "Refunds are available."),
            SimpleNamespace(extract_text=lambda: "The refund window is 30 days."),
        ],
    )
    with patch("ai_engine.rag.documents.PdfReader", return_value=fake_reader):
        result = processor.process("returns.pdf", b"%PDF-1.7 synthetic bytes")

    assert [page.page_number for page in result.pages] == [1, 2]
    assert [chunk.page_number for chunk in result.chunks] == [1, 2]
    assert "30 days" in result.chunks[1].text


def test_document_processor_rejects_unsafe_or_mismatched_uploads():
    processor = DocumentProcessor(max_upload_size_bytes=100)
    assert sanitize_upload_filename("C:\\uploads\\..\\policy.pdf") == "policy.pdf"

    with pytest.raises(DocumentProcessingError, match="Only PDF and DOCX"):
        processor.process("document.txt", b"arbitrary text")
    with pytest.raises(DocumentProcessingError, match="does not match PDF"):
        processor.process("document.pdf", b"not a pdf")
    with pytest.raises(DocumentProcessingError, match="size limit"):
        processor.process("document.docx", b"x" * 101)
    with pytest.raises(DocumentProcessingError, match="extraction failed"):
        processor.process("broken.docx", b"PK not a valid archive")


def test_document_processor_rejects_encrypted_and_page_overflow_pdfs():
    processor = DocumentProcessor(max_document_pages=1)
    encrypted_reader = SimpleNamespace(is_encrypted=True, pages=[])
    with (
        patch("ai_engine.rag.documents.PdfReader", return_value=encrypted_reader),
        pytest.raises(DocumentProcessingError, match="Encrypted"),
    ):
        processor.process("secret.pdf", b"%PDF-1.7 encrypted")

    too_many_pages = SimpleNamespace(
        is_encrypted=False,
        pages=[
            SimpleNamespace(extract_text=lambda: "Page one"),
            SimpleNamespace(extract_text=lambda: "Page two"),
        ],
    )
    with (
        patch("ai_engine.rag.documents.PdfReader", return_value=too_many_pages),
        pytest.raises(DocumentProcessingError, match="page limit"),
    ):
        processor.process("large.pdf", b"%PDF-1.7 pages")


def test_document_processor_bounds_extracted_text():
    processor = DocumentProcessor(max_extracted_text_chars=5)
    with pytest.raises(DocumentProcessingError, match="extracted text exceeds"):
        processor.process("large.docx", _docx_bytes("More than five characters."))


def test_chunker_respects_size_and_overlap():
    source = "First sentence is useful. " * 20
    chunks = chunk_text(source, chunk_size=120, overlap=25)

    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)
    assert any(chunks[0][-15:] in chunk for chunk in chunks[1:])


def test_fastembed_service_batches_and_uses_configured_model():
    batch_calls = []

    class FakeVector:
        def astype(self, dtype):
            return self

        def tolist(self):
            return [0.25] * 384

    class FakeTextEmbedding:
        @classmethod
        def list_supported_models(cls):
            return [{"model": "BAAI/bge-small-en-v1.5", "dim": 384}]

        def __init__(self, model_name, lazy_load):
            assert model_name == "BAAI/bge-small-en-v1.5"
            assert lazy_load

        def embed(self, texts, batch_size):
            batch_calls.append((list(texts), batch_size))
            return [FakeVector() for _ in texts]

        def query_embed(self, query):
            assert query == "refund policy"
            return iter([FakeVector()])

    with patch("fastembed.TextEmbedding", FakeTextEmbedding):
        service = FastEmbedEmbeddingService(batch_size=2)
        vectors = service.embed_documents(["first", "second", "third"])
        query_vector = service.embed_query("refund policy")

    assert service.dimensions == 384
    assert len(vectors) == 3
    assert [len(batch[0]) for batch in batch_calls] == [2, 1]
    assert len(query_vector) == 384


def test_ollama_provider_handles_success_and_unavailability():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "test-model:latest"}]},
            )
        return httpx.Response(
            200,
            json={"message": {"content": '{"answer":"Grounded response"}'}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OllamaLLMProvider(
        "http://ollama.test",
        "test-model",
        client=client,
    )
    assert provider.complete("system", "question") == '{"answer":"Grounded response"}'
    assert provider.health_check().available
    client.close()

    unavailable_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(503, json={"error": "offline"})
        )
    )
    unavailable = OllamaLLMProvider(
        "http://ollama.test",
        "test-model",
        client=unavailable_client,
    )
    with pytest.raises(LLMProviderError, match="request failed"):
        unavailable.complete("system", "question")
    assert not unavailable.health_check().available
    unavailable_client.close()


def test_groq_provider_wraps_sdk_failures_and_requires_configuration():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    class SuccessfulCompletions:
        @staticmethod
        def create(**kwargs):
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="Grounded Groq response")
                    )
                ]
            )

    successful_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SuccessfulCompletions()),
        models=SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id="test-model")])
        ),
        close=lambda: None,
    )
    successful_provider = GroqLLMProvider(
        api_key=None,
        model="test-model",
        client=successful_client,
    )
    assert (
        successful_provider.complete("system", "question") == "Grounded Groq response"
    )
    assert successful_provider.health_check().available

    class FakeCompletions:
        @staticmethod
        def create(**kwargs):
            raise APIConnectionError(request=request)

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions()),
        models=SimpleNamespace(list=list),
    )
    provider = GroqLLMProvider(
        api_key=None,
        model="test-model",
        client=fake_client,
    )
    with pytest.raises(LLMProviderError, match="Groq completion"):
        provider.complete("system", "question")

    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_llm_provider(Settings(_env_file=None, llm_provider="groq"))


def test_cloud_configuration_does_not_assume_personal_laptop_ollama():
    settings = Settings(
        _env_file=None,
        app_env="production",
        llm_provider="ollama",
        ollama_base_url="http://localhost:11434",
    )
    with pytest.raises(LLMConfigurationError, match="localhost"):
        create_llm_provider(settings)

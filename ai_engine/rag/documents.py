"""Safe PDF/DOCX extraction, normalization, and page-aware chunking."""

import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

from docx import Document as WordDocument
from pypdf import PdfReader


class DocumentProcessingError(ValueError):
    """Raised when an uploaded document cannot be safely processed."""


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a source page; DOCX pages are unavailable."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class TextChunk:
    """A text chunk with its original page number when available."""

    chunk_index: int
    page_number: int | None
    text: str


@dataclass(frozen=True)
class ProcessedDocument:
    """Validated document content and its extracted chunks."""

    filename: str
    file_type: str
    content_hash: str
    pages: tuple[ExtractedPage, ...]
    chunks: tuple[TextChunk, ...]


def sanitize_upload_filename(filename: str) -> str:
    """Keep only a normalized display basename; never use it as a path."""

    if not isinstance(filename, str):
        raise DocumentProcessingError("Uploaded filename must be text.")
    display_name = unicodedata.normalize(
        "NFC", filename.replace("\\", "/").split("/")[-1]
    )
    display_name = display_name.replace("\x00", "").strip()
    if not display_name or len(display_name) > 255 or display_name in {".", ".."}:
        raise DocumentProcessingError("Uploaded filename is invalid.")
    return display_name


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace while preserving paragraph boundaries."""

    normalized = unicodedata.normalize("NFC", text.replace("\x00", " "))
    normalized = (
        normalized.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    )
    normalized = re.sub(r"[^\S\n]+", " ", normalized)
    normalized = re.sub(r" *\n *", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text near paragraph/sentence boundaries with bounded overlap."""

    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size must be positive and overlap smaller than size.")

    normalized = normalize_text(text)
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        target_end = min(start + chunk_size, len(normalized))
        end = target_end
        if target_end < len(normalized):
            minimum_end = start + max(1, (target_end - start) * 2 // 3)
            for boundary in ("\n\n", "\n", ". ", "? ", "! ", " "):
                position = normalized.rfind(boundary, minimum_end, target_end)
                if position >= minimum_end:
                    end = position + len(boundary)
                    break

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break

        next_start = max(start + 1, end - overlap)
        while next_start < end and normalized[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


class DocumentProcessor:
    """Validate, extract, and chunk uploaded PDF and DOCX bytes."""

    def __init__(
        self,
        *,
        max_upload_size_bytes: int = 10 * 1024 * 1024,
        max_document_pages: int = 2000,
        max_docx_uncompressed_bytes: int = 50 * 1024 * 1024,
        max_extracted_text_chars: int = 5_000_000,
        chunk_size_chars: int = 1200,
        chunk_overlap_chars: int = 200,
    ) -> None:
        if max_upload_size_bytes < 1 or max_document_pages < 1:
            raise ValueError("Upload size and page limits must be positive.")
        if max_docx_uncompressed_bytes < 1:
            raise ValueError("DOCX expanded-size limit must be positive.")
        if max_extracted_text_chars < 1:
            raise ValueError("Extracted text limit must be positive.")
        if chunk_size_chars < 100 or not 0 <= chunk_overlap_chars < chunk_size_chars:
            raise ValueError("Chunk size must be at least 100 and exceed its overlap.")

        self.max_upload_size_bytes = max_upload_size_bytes
        self.max_document_pages = max_document_pages
        self.max_docx_uncompressed_bytes = max_docx_uncompressed_bytes
        self.max_extracted_text_chars = max_extracted_text_chars
        self.chunk_size_chars = chunk_size_chars
        self.chunk_overlap_chars = chunk_overlap_chars

    def process(self, filename: str, content: bytes) -> ProcessedDocument:
        """Return validated text chunks without writing uploaded data to disk."""

        display_name, extension, content_hash = self.validate_upload(filename, content)

        if extension == "pdf":
            if not content.startswith(b"%PDF-"):
                raise DocumentProcessingError("File content does not match PDF type.")
            pages = self._extract_pdf(content)
        else:
            pages = self._extract_docx(content)

        if not any(page.text for page in pages):
            raise DocumentProcessingError("Document contains no extractable text.")

        chunks: list[TextChunk] = []
        for page in pages:
            for text in chunk_text(
                page.text,
                self.chunk_size_chars,
                self.chunk_overlap_chars,
            ):
                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        page_number=page.page_number,
                        text=text,
                    )
                )
        if not chunks:
            raise DocumentProcessingError("Document contains no usable text chunks.")

        return ProcessedDocument(
            filename=display_name,
            file_type=extension,
            content_hash=content_hash,
            pages=tuple(pages),
            chunks=tuple(chunks),
        )

    def validate_upload(self, filename: str, content: bytes) -> tuple[str, str, str]:
        """Validate upload limits and return safe name, type, and SHA-256."""

        display_name = sanitize_upload_filename(filename)
        if not isinstance(content, bytes):
            raise DocumentProcessingError("Uploaded content must be bytes.")
        if not content:
            raise DocumentProcessingError("Uploaded document is empty.")
        if len(content) > self.max_upload_size_bytes:
            raise DocumentProcessingError("Uploaded document exceeds the size limit.")

        extension = display_name.rsplit(".", 1)[-1].lower()
        if extension not in {"pdf", "docx"}:
            raise DocumentProcessingError("Only PDF and DOCX documents are supported.")
        return display_name, extension, sha256(content).hexdigest()

    def _extract_pdf(self, content: bytes) -> list[ExtractedPage]:
        try:
            reader = PdfReader(BytesIO(content), strict=False)
            if reader.is_encrypted:
                raise DocumentProcessingError("Encrypted PDFs are not supported.")
            if len(reader.pages) > self.max_document_pages:
                raise DocumentProcessingError("PDF exceeds the page limit.")
            pages: list[ExtractedPage] = []
            total_chars = 0
            for page_number, page in enumerate(reader.pages, start=1):
                text = normalize_text(page.extract_text() or "")
                total_chars += len(text)
                if total_chars > self.max_extracted_text_chars:
                    raise DocumentProcessingError(
                        "PDF extracted text exceeds the configured limit."
                    )
                pages.append(
                    ExtractedPage(
                        page_number=page_number,
                        text=text,
                    )
                )
            return pages
        except DocumentProcessingError:
            raise
        except Exception as error:
            raise DocumentProcessingError("PDF extraction failed.") from error

    def _extract_docx(self, content: bytes) -> list[ExtractedPage]:
        try:
            with ZipFile(BytesIO(content)) as archive:
                entries = archive.infolist()
                if len(entries) > 2000:
                    raise DocumentProcessingError(
                        "DOCX contains too many archive entries."
                    )
                expanded_size = sum(entry.file_size for entry in entries)
                if expanded_size > self.max_docx_uncompressed_bytes:
                    raise DocumentProcessingError(
                        "DOCX expanded content exceeds the size limit."
                    )
                names = {entry.filename for entry in entries}
                if (
                    "[Content_Types].xml" not in names
                    or "word/document.xml" not in names
                ):
                    raise DocumentProcessingError(
                        "File content does not match DOCX type."
                    )

            document = WordDocument(BytesIO(content))
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            table_rows = [
                " | ".join(cell.text for cell in row.cells)
                for table in document.tables
                for row in table.rows
            ]
            text = normalize_text("\n".join(paragraphs + table_rows))
            if len(text) > self.max_extracted_text_chars:
                raise DocumentProcessingError(
                    "DOCX extracted text exceeds the configured limit."
                )
            return [ExtractedPage(page_number=None, text=text)]
        except DocumentProcessingError:
            raise
        except Exception as error:
            raise DocumentProcessingError("DOCX extraction failed.") from error

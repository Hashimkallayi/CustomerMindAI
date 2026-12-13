"""HTTP request and response schemas for the integrated application."""

from datetime import datetime
from typing import Literal

from pydantic import Field, model_validator

from ai_engine.evaluation.evaluator import RAGCaseMetrics, RAGMetricAverages
from backend.schemas.common import APIModel, RequiredText
from backend.schemas.conversation import ConversationRead
from backend.schemas.customer import CustomerRead
from backend.schemas.ticket import (
    TicketCategory,
    TicketDepartment,
    TicketPriority,
    TicketRead,
    TicketStatus,
)


class HealthResponse(APIModel):
    """Application and database readiness result."""

    status: Literal["ok", "degraded"]
    database: Literal["ok", "unavailable"]
    application: str


class CustomerListItem(CustomerRead):
    """Customer record with a synthetic-data indicator for the UI."""

    is_synthetic: bool


class TicketListItem(TicketRead):
    """Ticket row enriched with safe customer display fields."""

    customer_name: str
    customer_company: str | None
    is_synthetic: bool


class TicketPage(APIModel):
    """Paginated ticket results and count."""

    items: list[TicketListItem]
    total: int
    limit: int
    offset: int


class TicketDetail(TicketRead):
    """Full ticket record with its customer and ordered conversation."""

    customer: CustomerRead
    is_synthetic: bool
    conversations: list[ConversationRead]


class TicketStatusUpdate(APIModel):
    """Validated request to change a ticket's workflow status."""

    status: TicketStatus


class TicketPredictionRead(APIModel):
    """Four ticket predictions and their uncalibrated model probabilities."""

    category: TicketCategory
    sentiment: Literal["positive", "neutral", "negative"]
    priority: TicketPriority
    assigned_department: TicketDepartment
    confidence: float = Field(ge=0, le=1)
    field_confidences: dict[str, float]


class TicketAnalysisRead(APIModel):
    """Analysis result with human-confirmed fields called out."""

    ticket_id: int
    prediction: TicketPredictionRead
    preserved_manual_fields: list[str]


class BusinessAnalyticsRead(APIModel):
    """Observed counts, distributions, and trends from database records."""

    total_tickets: int
    open_tickets: int
    resolved_tickets: int
    average_resolution_hours: float | None
    resolution_duration_sample_count: int
    resolution_duration_missing_count: int
    resolution_duration_invalid_count: int
    status_distribution: dict[str, int]
    priority_distribution: dict[str, int]
    sentiment_distribution: dict[str, int]
    category_distribution: dict[str, int]
    department_workload: dict[str, int]
    monthly_ticket_volume: dict[str, int]
    category_trends: dict[str, dict[str, int]]


class InferredProblemRead(APIModel):
    """Text cluster with evidence IDs; its similarity is not a probability."""

    representative_terms: list[str]
    ticket_ids: list[int]
    confidence: float = Field(ge=0, le=1)
    is_inferred: Literal[True]


class EmergingCategoryRead(APIModel):
    """Category-volume increase labeled as an inference."""

    category: str
    recent_count: int
    previous_count: int
    growth_ratio: float | None
    is_inferred: Literal[True]


class ProblemDiscoveryRead(APIModel):
    """Observed metrics and model-derived issue patterns."""

    observed: BusinessAnalyticsRead
    recurring_problems: list[InferredProblemRead]
    emerging_categories: list[EmergingCategoryRead]
    analysis_window_days: int


class DashboardResponse(APIModel):
    """Real-data overview metrics, recent tickets, and inferred issues."""

    metrics: BusinessAnalyticsRead
    high_priority_tickets: int
    recent_tickets: list[TicketListItem]
    emerging_problems: list[InferredProblemRead]
    emerging_categories: list[EmergingCategoryRead]
    demo_data_present: bool


class CitationRead(APIModel):
    """Verified source reference displayed alongside AI answers."""

    source_id: str
    document_id: int
    filename: str
    page_number: int | None
    chunk_index: int
    label: str


class ChatRequest(APIModel):
    """Question submitted to the knowledge-grounded support assistant."""

    question: RequiredText = Field(max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class ChatResponse(APIModel):
    """Grounded answer, validated citations, and uncertainty indicators."""

    answer: str
    citations: list[CitationRead]
    facts: list[str]
    assumptions: list[str]
    conflicts: list[str]
    insufficient_evidence: bool


class KnowledgeSearchResult(APIModel):
    """Relevant knowledge chunk from hybrid retrieval."""

    document_id: int
    filename: str
    page_number: int | None
    chunk_index: int
    text: str
    score: float


class SettingsResponse(APIModel):
    """Safe runtime configuration; API keys are never returned."""

    llm_provider: Literal["groq", "ollama"]
    groq_model: str
    ollama_model: str
    ollama_base_url: str
    groq_api_key_configured: bool
    top_k: int
    min_dense_score: float
    rrf_constant: int
    max_context_chars: int


class SettingsUpdate(APIModel):
    """Runtime settings that can be changed without sending credentials."""

    llm_provider: Literal["groq", "ollama"] | None = None
    groq_model: str | None = Field(default=None, min_length=1, max_length=150)
    ollama_model: str | None = Field(default=None, min_length=1, max_length=150)
    ollama_base_url: str | None = Field(default=None, min_length=8, max_length=500)
    top_k: int | None = Field(default=None, ge=1, le=50)
    min_dense_score: float | None = Field(default=None, ge=-1, le=1)
    rrf_constant: int | None = Field(default=None, ge=1, le=500)
    max_context_chars: int | None = Field(default=None, ge=1000, le=100000)

    @model_validator(mode="after")
    def require_update(self) -> "SettingsUpdate":
        """Reject an empty settings operation."""

        if not self.model_fields_set:
            raise ValueError("At least one setting must be provided.")
        return self


class ProviderStatusResponse(APIModel):
    """Provider connection status without any credential material."""

    provider: Literal["groq", "ollama"]
    available: bool
    detail: str


class ReplyGenerateRequest(APIModel):
    """Request to generate an editable customer reply draft."""

    ticket_id: int = Field(gt=0)
    tone: Literal["professional", "friendly", "empathetic", "concise"] = "professional"


class ReplyEditRequest(APIModel):
    """Replacement text for a draft; edits always revoke previous approval."""

    text: RequiredText = Field(max_length=20_000)


class ReplyApprovalRequest(APIModel):
    """Human approver identity recorded with a draft approval."""

    approver: RequiredText = Field(max_length=150)


class ReplyDraftResponse(APIModel):
    """Persisted reply text, sources, and human approval status."""

    id: str
    ticket_id: int
    text: str
    tone: Literal["professional", "friendly", "empathetic", "concise"]
    sources: list[CitationRead]
    status: Literal["draft", "approved"]
    approved_by: str | None
    approved_at: datetime | None
    created_at: datetime
    updated_at: datetime
    requires_human_approval: Literal[True] = True


class EvaluationRunRequest(APIModel):
    """Repeatable run settings for the fixed RAG evaluation dataset."""

    top_k: int = Field(default=5, ge=1, le=50)


class EvaluationRunResponse(APIModel):
    """Persisted evaluation result with independent quality metrics."""

    id: int
    provider: Literal["groq", "ollama"]
    model: str
    dataset_version: int
    metrics: RAGMetricAverages
    cases: list[RAGCaseMetrics]
    created_at: datetime


class EvaluationHistoryResponse(APIModel):
    """Paginated evaluation history for provider/model comparisons."""

    items: list[EvaluationRunResponse]
    total: int
    limit: int
    offset: int

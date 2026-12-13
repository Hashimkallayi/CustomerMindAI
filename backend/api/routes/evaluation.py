"""RAG evaluation dataset, execution and persisted history endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ai_engine.evaluation import evaluate_rag, load_evaluation_dataset
from ai_engine.llm.base import LLMProviderError
from ai_engine.rag.embeddings import EmbeddingError
from ai_engine.rag.vector_store import VectorStoreError
from backend.dependencies.runtime import ApplicationRuntime, get_db, get_runtime
from backend.schemas.application import (
    EvaluationHistoryResponse,
    EvaluationRunRequest,
    EvaluationRunResponse,
)
from database.models import EvaluationRun

router = APIRouter(prefix="/evaluations", tags=["RAG evaluation"])


def _history_response(run: EvaluationRun) -> EvaluationRunResponse:
    """Convert a stored evaluation record to its public response schema."""

    return EvaluationRunResponse(
        id=run.id,
        provider=run.provider,
        model=run.model,
        dataset_version=run.dataset_version,
        metrics=run.report["metrics"],
        cases=run.report["cases"],
        created_at=run.created_at,
    )


@router.get("/dataset")
def get_evaluation_dataset() -> dict[str, object]:
    """Return the versioned evaluation cases used by the RAG laboratory."""

    return load_evaluation_dataset().model_dump(mode="json")


@router.post("/run", response_model=EvaluationRunResponse, status_code=201)
def run_evaluation(
    payload: EvaluationRunRequest,
    db: Session = Depends(get_db),
    runtime: ApplicationRuntime = Depends(get_runtime),
) -> EvaluationRunResponse:
    """Evaluate the configured RAG pipeline and persist separate metrics."""

    dataset = load_evaluation_dataset()
    try:
        services = runtime.rag_services()
        report = evaluate_rag(
            services.pipeline,
            dataset,
            top_k=payload.top_k,
        )
    except (LLMProviderError, EmbeddingError, VectorStoreError) as error:
        raise HTTPException(
            status_code=503,
            detail="RAG evaluation could not complete with the configured services.",
        ) from error

    model = (
        runtime.settings.groq_model
        if runtime.settings.llm_provider == "groq"
        else runtime.settings.ollama_model
    )
    record = EvaluationRun(
        provider=runtime.settings.llm_provider,
        model=model,
        dataset_version=dataset.version,
        report=report.model_dump(mode="json"),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _history_response(record)


@router.get("/history", response_model=EvaluationHistoryResponse)
def evaluation_history(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> EvaluationHistoryResponse:
    """Return stored runs for historical review and provider comparison."""

    items = db.scalars(
        select(EvaluationRun)
        .order_by(EvaluationRun.created_at.desc(), EvaluationRun.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    total = int(db.scalar(select(func.count()).select_from(EvaluationRun)) or 0)
    return EvaluationHistoryResponse(
        items=[_history_response(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )

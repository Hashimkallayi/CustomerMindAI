"""Small, deterministic retrieval evaluation utilities."""

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from ai_engine.rag.pipeline import RAGPipeline
from ai_engine.rag.retrieval import RankedChunk


class RetrievalEvaluator(Protocol):
    """Interface required to evaluate a retrieval implementation."""

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
    ) -> list[RankedChunk]: ...


class EvaluationCase(BaseModel):
    """Question and expected document/page from the fixed evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1)
    expected_document: str = Field(min_length=1)
    expected_page: int | None = Field(default=None, ge=1)
    expected_answer: str | None = Field(default=None, min_length=1)
    expected_facts: list[str] = Field(default_factory=list)


class EvaluationDataset(BaseModel):
    """Versioned list of source-grounded retrieval test cases."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1)
    cases: list[EvaluationCase] = Field(min_length=1)


class EvaluationReport(BaseModel):
    """Measurable retrieval metrics for a fixed dataset and top-K."""

    question_count: int
    expected_source_hits: int
    top_one_source_hits: int
    recall_at_k: float
    top_one_source_accuracy: float
    mean_reciprocal_rank: float


class RAGCaseMetrics(BaseModel):
    """Independent per-question measurements; these are not an accuracy score."""

    model_config = ConfigDict(extra="forbid")

    question: str
    retrieval_precision: float
    retrieval_recall: float
    answer_relevance: float | None
    faithfulness: float
    citation_correctness: float
    context_relevance: float
    retrieved_documents: list[str]
    cited_documents: list[str]


class RAGMetricAverages(BaseModel):
    """Separate dataset means for each RAG evaluation dimension."""

    model_config = ConfigDict(extra="forbid")

    retrieval_precision: float
    retrieval_recall: float
    answer_relevance: float | None
    faithfulness: float
    citation_correctness: float
    context_relevance: float


class RAGEvaluationReport(BaseModel):
    """Case-level results and uncombined metric means."""

    model_config = ConfigDict(extra="forbid")

    question_count: int
    metrics: RAGMetricAverages
    cases: list[RAGCaseMetrics]


def load_evaluation_dataset(path: Path | None = None) -> EvaluationDataset:
    """Load and validate the committed JSON evaluation set."""

    dataset_path = path or (
        Path(__file__).resolve().parents[2]
        / "data"
        / "evaluation_dataset"
        / "rag_eval.json"
    )
    try:
        raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Could not load RAG evaluation dataset: {dataset_path}"
        ) from error
    return EvaluationDataset.model_validate(raw_data)


def evaluate_retrieval(
    retriever: RetrievalEvaluator,
    dataset: EvaluationDataset,
    *,
    top_k: int = 5,
) -> EvaluationReport:
    """Measure expected-source recall, top-one accuracy, and MRR."""

    if not 1 <= top_k <= 50:
        raise ValueError("Evaluation top_k must be between 1 and 50.")

    source_hits = 0
    top_one_hits = 0
    reciprocal_rank_sum = 0.0
    for case in dataset.cases:
        results = retriever.retrieve(case.question, top_k=top_k)
        expected_positions = [
            index
            for index, result in enumerate(results, start=1)
            if result.chunk.filename == case.expected_document
            and (
                case.expected_page is None
                or result.chunk.page_number == case.expected_page
            )
        ]
        if expected_positions:
            source_hits += 1
            reciprocal_rank_sum += 1.0 / expected_positions[0]
        if expected_positions and expected_positions[0] == 1:
            top_one_hits += 1

    count = len(dataset.cases)
    return EvaluationReport(
        question_count=count,
        expected_source_hits=source_hits,
        top_one_source_hits=top_one_hits,
        recall_at_k=source_hits / count,
        top_one_source_accuracy=top_one_hits / count,
        mean_reciprocal_rank=reciprocal_rank_sum / count,
    )


def evaluate_rag(
    pipeline: RAGPipeline,
    dataset: EvaluationDataset,
    *,
    top_k: int = 5,
) -> RAGEvaluationReport:
    """Evaluate the actual retrieval and generation pipeline using fixed references.

    Answer relevance and faithfulness use lexical overlap with reference answers and
    cited evidence. These deterministic proxies are repeatable, but do not replace
    expert review or semantic evaluation.
    """

    if not 1 <= top_k <= 50:
        raise ValueError("Evaluation top_k must be between 1 and 50.")

    case_results: list[RAGCaseMetrics] = []
    for case in dataset.cases:
        matches = pipeline.retriever.retrieve(case.question, top_k=top_k)
        answer = pipeline.answer_with_matches(case.question, matches)
        relevant = [
            match
            for match in matches
            if match.chunk.filename == case.expected_document
            and (
                case.expected_page is None
                or match.chunk.page_number == case.expected_page
            )
        ]
        retrieval_precision = len(relevant) / len(matches) if matches else 0.0
        retrieval_recall = float(bool(relevant))
        relevance_terms = _content_terms(" ".join(case.expected_facts) or case.question)
        context_relevance = (
            sum(
                len(relevance_terms & _content_terms(match.chunk.text))
                / len(relevance_terms | _content_terms(match.chunk.text))
                for match in matches
            )
            / len(matches)
            if matches and relevance_terms
            else 0.0
        )

        cited_by_id = {citation.source_id: citation for citation in answer.citations}
        supported_texts = [
            match.chunk.text
            for index, match in enumerate(matches, start=1)
            if f"S{index}" in cited_by_id
        ]
        answer_terms = _content_terms(answer.answer)
        supported_terms = (
            set().union(*(_content_terms(text) for text in supported_texts))
            if supported_texts
            else set()
        )
        faithfulness = (
            len(answer_terms & supported_terms) / len(answer_terms)
            if answer_terms
            else 0.0
        )
        cited_documents = [citation.filename for citation in answer.citations]
        correct_citations = sum(
            citation.filename == case.expected_document
            and (
                case.expected_page is None or citation.page_number == case.expected_page
            )
            for citation in answer.citations
        )
        citation_correctness = (
            correct_citations / len(answer.citations) if answer.citations else 0.0
        )
        answer_relevance = (
            _token_f1(answer.answer, case.expected_answer)
            if case.expected_answer is not None
            else None
        )
        case_results.append(
            RAGCaseMetrics(
                question=case.question,
                retrieval_precision=retrieval_precision,
                retrieval_recall=retrieval_recall,
                answer_relevance=answer_relevance,
                faithfulness=faithfulness,
                citation_correctness=citation_correctness,
                context_relevance=context_relevance,
                retrieved_documents=[match.chunk.filename for match in matches],
                cited_documents=cited_documents,
            )
        )

    answer_relevance_values = [
        case.answer_relevance
        for case in case_results
        if case.answer_relevance is not None
    ]
    return RAGEvaluationReport(
        question_count=len(case_results),
        metrics=RAGMetricAverages(
            retrieval_precision=_mean(
                case.retrieval_precision for case in case_results
            ),
            retrieval_recall=_mean(case.retrieval_recall for case in case_results),
            answer_relevance=(
                _mean(answer_relevance_values) if answer_relevance_values else None
            ),
            faithfulness=_mean(case.faithfulness for case in case_results),
            citation_correctness=_mean(
                case.citation_correctness for case in case_results
            ),
            context_relevance=_mean(case.context_relevance for case in case_results),
        ),
        cases=case_results,
    )


def _content_terms(text: str) -> set[str]:
    """Extract normalized content tokens for simple, deterministic comparisons."""

    stop_words = {
        "the",
        "and",
        "for",
        "from",
        "with",
        "that",
        "this",
        "what",
        "where",
        "when",
        "how",
        "can",
        "are",
        "was",
        "were",
        "have",
        "has",
        "you",
        "your",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.casefold())
        if len(token) > 2 and token not in stop_words
    }


def _token_f1(answer: str, expected: str) -> float:
    """Compute content-token F1 against a reference answer."""

    answer_terms = _content_terms(answer)
    expected_terms = _content_terms(expected)
    if not answer_terms or not expected_terms:
        return 0.0
    overlap = len(answer_terms & expected_terms)
    precision = overlap / len(answer_terms)
    recall = overlap / len(expected_terms)
    return 2 * precision * recall / (precision + recall) if overlap else 0.0


def _mean(values: Iterable[float]) -> float:
    """Return a deterministic arithmetic mean for non-empty metric values."""

    items = list(values)
    return sum(items) / len(items) if items else 0.0

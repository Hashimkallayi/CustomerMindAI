"""Database-backed customer-support metrics and problem discovery."""

import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Ticket
from database.validation import (
    DEPARTMENTS,
    PRIORITIES,
    SENTIMENTS,
    TICKET_CATEGORIES,
    TICKET_STATUSES,
)

_MIN_CLUSTER_SIMILARITY = 0.1


@dataclass(frozen=True)
class BusinessAnalytics:
    """Observed counts and trends calculated from persisted ticket records."""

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


@dataclass(frozen=True)
class InferredProblem:
    """A TF-IDF cluster; confidence is mean centroid cosine similarity, not probability."""

    representative_terms: tuple[str, ...]
    ticket_ids: tuple[int, ...]
    confidence: float
    is_inferred: bool = True


@dataclass(frozen=True)
class EmergingCategory:
    """An inferred category increase compared with the preceding equal window."""

    category: str
    recent_count: int
    previous_count: int
    growth_ratio: float | None
    is_inferred: bool = True


@dataclass(frozen=True)
class ProblemDiscovery:
    """Observed ticket metrics kept separate from inferred issue patterns."""

    observed: BusinessAnalytics
    recurring_problems: tuple[InferredProblem, ...]
    emerging_categories: tuple[EmergingCategory, ...]
    analysis_window_days: int


class BusinessAnalyticsService:
    """Calculate dashboard metrics directly from the SQLAlchemy ticket table."""

    @staticmethod
    def analyze(
        db: Session,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> BusinessAnalytics:
        """Return observed ticket counts, resolution times, and time trends."""

        if since is not None and until is not None and since > until:
            raise ValueError("The start of the analytics window must precede its end.")

        statement = select(
            Ticket.id,
            Ticket.status,
            Ticket.priority,
            Ticket.sentiment,
            Ticket.category,
            Ticket.assigned_department,
            Ticket.created_at,
            Ticket.resolved_at,
        )
        if since is not None:
            statement = statement.where(Ticket.created_at >= since)
        if until is not None:
            statement = statement.where(Ticket.created_at <= until)
        records = [dict(row) for row in db.execute(statement).mappings().all()]
        frame = pd.DataFrame.from_records(records)
        return _build_analytics(frame)


class CustomerProblemDiscoveryService:
    """Identify recurring text themes and recent category-volume increases."""

    def analyze(
        self,
        db: Session,
        *,
        days: int = 90,
        min_cluster_size: int = 2,
        now: datetime | None = None,
    ) -> ProblemDiscovery:
        """Analyze real ticket records; label model-derived findings as inferred."""

        if not 1 <= days <= 3650:
            raise ValueError("Analysis window must be between 1 and 3650 days.")
        if not 2 <= min_cluster_size <= 100:
            raise ValueError("Minimum cluster size must be between 2 and 100.")
        analysis_time = now or datetime.now(UTC)
        cutoff = analysis_time - timedelta(days=days)
        records = [
            dict(row)
            for row in db.execute(
                select(
                    Ticket.id,
                    Ticket.subject,
                    Ticket.description,
                    Ticket.category,
                    Ticket.sentiment,
                    Ticket.status,
                    Ticket.priority,
                    Ticket.assigned_department,
                    Ticket.created_at,
                    Ticket.resolved_at,
                )
                .where(Ticket.created_at >= cutoff)
                .where(Ticket.created_at <= analysis_time)
            )
            .mappings()
            .all()
        ]
        frame = pd.DataFrame.from_records(records)
        observed = _build_analytics(frame)
        return ProblemDiscovery(
            observed=observed,
            recurring_problems=_cluster_recurring_problems(
                frame,
                min_cluster_size=min_cluster_size,
            ),
            emerging_categories=(
                _find_emerging_categories(frame, analysis_time) if days >= 28 else ()
            ),
            analysis_window_days=days,
        )


def _build_analytics(frame: pd.DataFrame) -> BusinessAnalytics:
    """Build metrics from a ticket DataFrame, including explicit missing-data counts."""

    total = len(frame)
    if frame.empty:
        frame = pd.DataFrame(
            columns=(
                "status",
                "priority",
                "sentiment",
                "category",
                "assigned_department",
                "created_at",
                "resolved_at",
            )
        )
    else:
        frame = frame.copy()
        frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
        frame["resolved_at"] = pd.to_datetime(frame["resolved_at"], utc=True)

    resolved_mask = frame["status"].isin(("resolved", "closed"))
    if total:
        resolution_hours = (
            (
                frame.loc[resolved_mask, "resolved_at"]
                - frame.loc[resolved_mask, "created_at"]
            )
            .dt.total_seconds()
            .div(3600)
        )
    else:
        resolution_hours = pd.Series(dtype="float64")
    available_resolution = resolution_hours.dropna()
    valid_resolution = available_resolution[available_resolution >= 0]
    invalid_resolution_count = int((available_resolution < 0).sum())
    missing_resolution_count = int(resolved_mask.sum()) - len(available_resolution)

    month_strings = (
        frame["created_at"].dt.tz_convert(None).dt.to_period("M").astype(str)
        if total
        else pd.Series(dtype=str)
    )
    frame["_month"] = month_strings
    monthly_counts = (
        frame.groupby("_month", dropna=True).size().sort_index().astype(int).to_dict()
    )
    category_values = frame["category"].fillna("unclassified")
    trend_frame = pd.DataFrame({"month": frame["_month"], "category": category_values})
    trend_counts = trend_frame.groupby(["category", "month"], dropna=True).size()
    category_trends: dict[str, dict[str, int]] = {}
    for (category, month), count in trend_counts.items():
        category_trends.setdefault(str(category), {})[str(month)] = int(count)

    department_open = frame.loc[
        frame["status"].isin(("open", "in_progress")), "assigned_department"
    ].fillna("unassigned")
    return BusinessAnalytics(
        total_tickets=total,
        open_tickets=int((~resolved_mask).sum()),
        resolved_tickets=int(resolved_mask.sum()),
        average_resolution_hours=(
            float(valid_resolution.mean()) if not valid_resolution.empty else None
        ),
        resolution_duration_sample_count=len(valid_resolution),
        resolution_duration_missing_count=missing_resolution_count,
        resolution_duration_invalid_count=invalid_resolution_count,
        status_distribution=_distribution(frame["status"], TICKET_STATUSES),
        priority_distribution=_distribution(frame["priority"], PRIORITIES),
        sentiment_distribution=_distribution(frame["sentiment"], SENTIMENTS),
        category_distribution=_distribution(frame["category"], TICKET_CATEGORIES),
        department_workload=_distribution(department_open, DEPARTMENTS, "unassigned"),
        monthly_ticket_volume={
            str(key): int(value) for key, value in monthly_counts.items()
        },
        category_trends=category_trends,
    )


def _distribution(
    values: pd.Series,
    labels: tuple[str, ...],
    missing_label: str = "unclassified",
) -> dict[str, int]:
    """Return a stable count for each known label plus any missing values."""

    counts = {label: 0 for label in labels}
    counts[missing_label] = 0
    for value, count in values.fillna(missing_label).value_counts().items():
        normalized = str(value)
        counts[normalized] = int(counts.get(normalized, 0) + count)
    return counts


def _cluster_recurring_problems(
    frame: pd.DataFrame,
    *,
    min_cluster_size: int,
) -> tuple[InferredProblem, ...]:
    """Cluster ticket text with TF-IDF and MiniBatchKMeans."""

    if len(frame) < min_cluster_size:
        return ()
    texts = [
        f"{row.subject} {row.description}".strip()
        for row in frame.itertuples(index=False)
    ]
    usable_indices = [
        index
        for index, text in enumerate(texts)
        if any(
            token.casefold() not in ENGLISH_STOP_WORDS
            for token in re.findall(r"[A-Za-z0-9]{2,}", text)
        )
    ]
    if len(usable_indices) < min_cluster_size:
        return ()

    usable_texts = [texts[index] for index in usable_indices]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=2000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(usable_texts)
    unique_vectors = {
        (
            tuple(matrix.getrow(index).indices),
            tuple(np.round(matrix.getrow(index).data, 8)),
        )
        for index in range(matrix.shape[0])
    }
    cluster_count = min(
        max(1, round(math.sqrt(len(usable_texts) / 2))),
        len(unique_vectors),
        len(usable_texts),
    )
    if cluster_count < 1:
        return ()
    model = MiniBatchKMeans(
        n_clusters=cluster_count,
        random_state=42,
        batch_size=min(1024, max(32, len(usable_texts))),
        n_init=3,
    )
    labels = model.fit_predict(matrix)
    original_rows = frame.iloc[usable_indices]
    feature_names = vectorizer.get_feature_names_out()
    patterns: list[InferredProblem] = []
    for cluster_id in range(cluster_count):
        member_positions = np.flatnonzero(labels == cluster_id)
        if len(member_positions) < min_cluster_size:
            continue
        centroid = model.cluster_centers_[cluster_id].reshape(1, -1)
        similarities = cosine_similarity(matrix[member_positions], centroid).ravel()
        mean_similarity = float(similarities.mean()) if len(similarities) else 0.0
        if mean_similarity < _MIN_CLUSTER_SIMILARITY:
            continue
        top_feature_indices = np.argsort(centroid.ravel())[::-1]
        terms = tuple(
            str(feature_names[index])
            for index in top_feature_indices
            if centroid.ravel()[index] > 0
        )[:5]
        member_rows = original_rows.iloc[member_positions]
        patterns.append(
            InferredProblem(
                representative_terms=terms,
                ticket_ids=tuple(
                    sorted(int(ticket_id) for ticket_id in member_rows["id"])
                ),
                confidence=mean_similarity,
            )
        )
    return tuple(
        sorted(patterns, key=lambda pattern: len(pattern.ticket_ids), reverse=True)
    )


def _find_emerging_categories(
    frame: pd.DataFrame,
    now: datetime,
) -> tuple[EmergingCategory, ...]:
    """Flag observed category volume increases over two equal 14-day windows."""

    if frame.empty:
        return ()
    created = pd.to_datetime(frame["created_at"], utc=True)
    current_time = pd.Timestamp(now)
    if current_time.tzinfo is None:
        current_time = current_time.tz_localize("UTC")
    else:
        current_time = current_time.tz_convert("UTC")
    recent_start = current_time - pd.Timedelta(days=14)
    previous_start = current_time - pd.Timedelta(days=28)
    recent_mask = (created > recent_start) & (created <= current_time)
    previous_mask = (created > previous_start) & (created <= recent_start)
    categories = frame["category"].fillna("unclassified")
    recent = categories[recent_mask].value_counts()
    previous = categories[previous_mask].value_counts()

    emerging: list[EmergingCategory] = []
    for category, recent_count_value in recent.items():
        recent_count = int(recent_count_value)
        previous_count = int(previous.get(category, 0))
        if recent_count < 2 or recent_count <= previous_count:
            continue
        growth = float(recent_count / previous_count) if previous_count else None
        emerging.append(
            EmergingCategory(
                category=str(category),
                recent_count=recent_count,
                previous_count=previous_count,
                growth_ratio=growth,
            )
        )
    return tuple(sorted(emerging, key=lambda item: item.recent_count, reverse=True))

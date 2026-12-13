"""Local, supervised baseline for support-ticket classification."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy.orm import Session

from database.repositories.ticket_repository import TicketRepository
from database.validation import (
    DEPARTMENTS,
    PRIORITIES,
    SENTIMENTS,
    TICKET_CATEGORIES,
)


@dataclass(frozen=True)
class TicketPrediction:
    """Predicted ticket labels and their model probability estimates."""

    category: str
    sentiment: str
    priority: str
    assigned_department: str
    confidence: float
    field_confidences: dict[str, float]


@dataclass(frozen=True)
class TicketTrainingExample:
    """Labeled training row accepted by the local classifier."""

    text: str
    category: str
    sentiment: str
    priority: str
    assigned_department: str


def _synthetic_training_examples() -> tuple[TicketTrainingExample, ...]:
    """Return a small reproducible training corpus, never written to production."""

    rows = (
        (
            "invoice charged twice duplicate payment",
            "billing",
            "negative",
            "urgent",
            "billing",
        ),
        (
            "question about invoice line items",
            "billing",
            "neutral",
            "medium",
            "billing",
        ),
        ("request to change subscription plan", "billing", "neutral", "low", "billing"),
        (
            "refund request after unexpected renewal",
            "billing",
            "negative",
            "high",
            "billing",
        ),
        (
            "cannot sign in account password reset fails",
            "account",
            "negative",
            "high",
            "technical_support",
        ),
        (
            "update profile address and account details",
            "account",
            "neutral",
            "low",
            "customer_success",
        ),
        ("account access restored thank you", "account", "positive", "low", "support"),
        (
            "locked out of account before urgent deadline",
            "account",
            "negative",
            "urgent",
            "technical_support",
        ),
        (
            "application crashes on every launch",
            "technical",
            "negative",
            "urgent",
            "technical_support",
        ),
        (
            "integration api returns an error",
            "technical",
            "negative",
            "high",
            "technical_support",
        ),
        (
            "how to configure the application settings",
            "technical",
            "neutral",
            "medium",
            "technical_support",
        ),
        (
            "technical issue resolved excellent help",
            "technical",
            "positive",
            "low",
            "support",
        ),
        (
            "tracking page has no recent shipment update",
            "shipping",
            "negative",
            "high",
            "support",
        ),
        (
            "where can I find the delivery tracking link",
            "shipping",
            "neutral",
            "medium",
            "customer_success",
        ),
        ("package arrived safely thank you", "shipping", "positive", "low", "support"),
        (
            "urgent shipment delayed for a scheduled event",
            "shipping",
            "negative",
            "urgent",
            "customer_success",
        ),
        (
            "request a product feature for team workflow",
            "product",
            "neutral",
            "medium",
            "customer_success",
        ),
        (
            "product setting is confusing and frustrating",
            "product",
            "negative",
            "high",
            "support",
        ),
        (
            "feature works well thanks for the improvement",
            "product",
            "positive",
            "low",
            "support",
        ),
        (
            "product unavailable for all users",
            "product",
            "negative",
            "urgent",
            "technical_support",
        ),
        (
            "general question about available support options",
            "other",
            "neutral",
            "low",
            "customer_success",
        ),
        (
            "please help with an unresolved service request",
            "other",
            "negative",
            "high",
            "support",
        ),
        (
            "thank you for the quick and friendly assistance",
            "other",
            "positive",
            "low",
            "customer_success",
        ),
        (
            "urgent assistance needed with an unexpected issue",
            "other",
            "negative",
            "urgent",
            "support",
        ),
    )
    return tuple(
        TicketTrainingExample(text, category, sentiment, priority, department)
        for text, category, sentiment, priority, department in rows
    )


class TicketClassifier:
    """Train one TF-IDF/logistic-regression model for each ticket attribute."""

    _LABELS: ClassVar[dict[str, tuple[str, ...]]] = {
        "category": TICKET_CATEGORIES,
        "sentiment": SENTIMENTS,
        "priority": PRIORITIES,
        "assigned_department": DEPARTMENTS,
    }

    def __init__(self) -> None:
        self._models: dict[str, Pipeline] = {}

    def fit(self, examples: Sequence[TicketTrainingExample] | None = None) -> None:
        """Fit local models from the bundled synthetic baseline examples."""

        training_examples = (
            examples if examples is not None else _synthetic_training_examples()
        )
        if not training_examples:
            raise ValueError("At least one labelled training example is required.")

        texts = [example.text for example in training_examples]
        models: dict[str, Pipeline] = {}
        for attribute, allowed_labels in self._LABELS.items():
            labels = [getattr(example, attribute) for example in training_examples]
            unknown_labels = set(labels) - set(allowed_labels)
            if unknown_labels:
                raise ValueError(
                    f"Training data contains invalid {attribute} labels: "
                    f"{', '.join(sorted(unknown_labels))}."
                )
            if set(labels) != set(allowed_labels):
                raise ValueError(
                    f"Training data must cover all allowed {attribute} labels."
                )
            model = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            lowercase=True,
                            strip_accents="unicode",
                            ngram_range=(1, 2),
                            sublinear_tf=True,
                        ),
                    ),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=500,
                            random_state=42,
                        ),
                    ),
                ]
            )
            model.fit(texts, labels)
            models[attribute] = model
        self._models = models

    def predict(self, subject: str, description: str) -> TicketPrediction:
        """Predict all ticket labels and expose per-label probability estimates."""

        if not isinstance(subject, str) or not isinstance(description, str):
            raise TypeError("Ticket subject and description must be strings.")
        text = f"{subject.strip()} {description.strip()}".strip()
        if not text:
            raise ValueError("Ticket subject and description cannot both be empty.")
        if not self._models:
            self.fit()

        predictions: dict[str, str] = {}
        confidences: dict[str, float] = {}
        for attribute, model in self._models.items():
            probabilities = model.predict_proba([text])[0]
            best_index = int(probabilities.argmax())
            predictions[attribute] = str(model.classes_[best_index])
            confidences[attribute] = float(probabilities[best_index])

        return TicketPrediction(
            category=predictions["category"],
            sentiment=predictions["sentiment"],
            priority=predictions["priority"],
            assigned_department=predictions["assigned_department"],
            confidence=min(confidences.values()),
            field_confidences=confidences,
        )


@dataclass(frozen=True)
class TicketAnalysisResult:
    """Prediction plus applied ticket state and protected manual fields."""

    ticket_id: int
    prediction: TicketPrediction
    preserved_manual_fields: tuple[str, ...]


class TicketIntelligenceService:
    """Coordinate local prediction, ticket persistence, and manual overrides."""

    def __init__(self, classifier: TicketClassifier | None = None) -> None:
        self.classifier = classifier or TicketClassifier()

    def create_and_analyze(
        self,
        db: Session,
        customer_id: int,
        subject: str,
        description: str,
    ) -> TicketAnalysisResult:
        """Create a ticket and run analysis in the caller's transaction."""

        ticket = TicketRepository.create(db, customer_id, subject, description)
        result = self.analyze(db, ticket.id)
        if result is None:
            raise RuntimeError("Newly created ticket could not be reloaded.")
        return result

    def analyze(self, db: Session, ticket_id: int) -> TicketAnalysisResult | None:
        """Analyze a ticket while preserving every human-confirmed field."""

        ticket = TicketRepository.get_by_id(db, ticket_id)
        if ticket is None:
            return None

        prediction = self.classifier.predict(ticket.subject, ticket.description)
        preserved_fields = tuple(
            field_name
            for field_name, is_manual in (
                ("category", ticket.category_is_manual),
                ("sentiment", ticket.sentiment_is_manual),
                ("priority", ticket.priority_is_manual),
                ("assigned_department", ticket.assigned_department_is_manual),
            )
            if is_manual
        )
        updated = TicketRepository.update_analysis(
            db,
            ticket.id,
            prediction.category,
            prediction.sentiment,
            prediction.priority,
            prediction.assigned_department,
            confidence=prediction.confidence,
        )
        if updated is None:
            return None
        return TicketAnalysisResult(
            ticket_id=updated.id,
            prediction=prediction,
            preserved_manual_fields=preserved_fields,
        )

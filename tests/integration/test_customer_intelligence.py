"""Integration coverage for Stage 3 services using isolated synthetic records."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from ai_engine.analytics import (
    BusinessAnalyticsService,
    CustomerProblemDiscoveryService,
)
from ai_engine.rag.pipeline import Citation, GroundedAnswer
from ai_engine.replies import ReplyDraftService, ReplyTone
from ai_engine.ticket_intelligence import TicketIntelligenceService
from database.models import Ticket
from database.repositories.conversation_repository import ConversationRepository
from database.repositories.customer_repository import CustomerRepository
from database.repositories.ticket_repository import TicketRepository


class FakeProvider:
    """Capture generation input without network access."""

    def __init__(self, response: str):
        self.response = response
        self.prompts: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append((system_prompt, user_prompt))
        return self.response

    def health_check(self):
        return SimpleNamespace(available=True, detail="test provider")

    def close(self) -> None:
        return None


class FakeRAG:
    """Return a known cited answer and retain the retrieval query."""

    def __init__(self):
        self.question: str | None = None

    def answer(self, question: str) -> GroundedAnswer:
        self.question = question
        return GroundedAnswer(
            answer="The guide describes a 30-day refund window.",
            citations=(Citation("S1", 1, "returns.pdf", 2, 0),),
            facts=("Eligible subscriptions have a 30-day refund window.",),
            assumptions=(),
            conflicts=(),
            insufficient_evidence=False,
        )


def test_ticket_intelligence_preserves_per_field_human_overrides(db_session):
    customer = CustomerRepository.create(
        db_session, "Synthetic Customer", "stage3@example.test"
    )
    ticket = TicketRepository.create(
        db_session,
        customer.id,
        "Invoice charged twice",
        "The invoice appears to show a duplicate payment.",
    )
    TicketRepository.set_human_override(db_session, ticket.id, "category", "product")
    TicketRepository.set_human_override(db_session, ticket.id, "priority", "high")

    result = TicketIntelligenceService().analyze(db_session, ticket.id)

    assert result is not None
    refreshed = TicketRepository.get_by_id(db_session, ticket.id)
    assert refreshed is not None
    assert refreshed.category == "product"
    assert refreshed.priority == "high"
    assert refreshed.category_is_manual and refreshed.priority_is_manual
    assert refreshed.sentiment == result.prediction.sentiment
    assert refreshed.assigned_department == result.prediction.assigned_department
    assert set(result.preserved_manual_fields) == {"category", "priority"}
    assert refreshed.analysis_confidence == result.prediction.confidence


def test_ticket_creation_can_run_intelligence_in_same_transaction(db_session):
    customer = CustomerRepository.create(
        db_session, "Creation Example", "create-stage3@example.test"
    )
    result = TicketIntelligenceService().create_and_analyze(
        db_session,
        customer.id,
        "Application crashes after sign in",
        "The application exits with an error after the customer signs in.",
    )

    ticket = TicketRepository.get_by_id(db_session, result.ticket_id)
    assert ticket is not None
    assert ticket.analysis_confidence is not None
    assert 0 <= ticket.analysis_confidence <= 1


def test_business_analytics_uses_database_and_reports_missing_resolution_times(
    db_session,
):
    customer = CustomerRepository.create(
        db_session, "Analytics Example", "analytics-stage3@example.test"
    )
    now = datetime(2026, 2, 1, tzinfo=UTC)
    resolved_at = now - timedelta(days=3)
    db_session.add_all(
        [
            Ticket(
                customer_id=customer.id,
                subject="Synthetic resolved billing issue",
                description="Synthetic invoice clarification.",
                category="billing",
                priority="high",
                status="resolved",
                sentiment="negative",
                assigned_department="billing",
                created_at=resolved_at,
                resolved_at=resolved_at + timedelta(hours=4),
            ),
            Ticket(
                customer_id=customer.id,
                subject="Synthetic resolution timestamp missing",
                description="This resolved record has no duration.",
                category="account",
                priority="low",
                status="closed",
                sentiment="neutral",
                assigned_department="support",
                created_at=now - timedelta(days=2),
            ),
            Ticket(
                customer_id=customer.id,
                subject="Synthetic open question",
                description="Waiting for a support response.",
                category=None,
                priority="medium",
                status="open",
                sentiment=None,
                assigned_department=None,
                created_at=now - timedelta(days=1),
            ),
        ]
    )
    db_session.flush()

    report = BusinessAnalyticsService.analyze(db_session)

    assert report.total_tickets == 3
    assert report.open_tickets == 1
    assert report.resolved_tickets == 2
    assert report.average_resolution_hours == 4
    assert report.resolution_duration_sample_count == 1
    assert report.resolution_duration_missing_count == 1
    assert report.priority_distribution["high"] == 1
    assert report.sentiment_distribution["unclassified"] == 1
    assert report.category_distribution["unclassified"] == 1
    assert report.department_workload["unassigned"] == 1
    assert sum(report.monthly_ticket_volume.values()) == 3


def test_analytics_handles_empty_database_without_fabricated_values(db_session):
    report = BusinessAnalyticsService.analyze(db_session)
    discovery = CustomerProblemDiscoveryService().analyze(db_session)

    assert report.total_tickets == 0
    assert report.average_resolution_hours is None
    assert report.resolution_duration_sample_count == 0
    assert all(value == 0 for value in report.status_distribution.values())
    assert discovery.observed.total_tickets == 0
    assert discovery.recurring_problems == ()
    assert discovery.emerging_categories == ()


def test_problem_discovery_separates_observed_and_inferred_findings(db_session):
    customer = CustomerRepository.create(
        db_session, "Discovery Example", "discovery-stage3@example.test"
    )
    now = datetime(2026, 3, 1, tzinfo=UTC)
    recent = [
        Ticket(
            customer_id=customer.id,
            subject="Password reset fails during account login",
            description="Login returns an error after submitting the password reset form.",
            category="technical",
            priority="high",
            status="open",
            sentiment="negative",
            assigned_department="technical_support",
            created_at=now - timedelta(days=day),
        )
        for day in (1, 2, 3, 4)
    ]
    previous = Ticket(
        customer_id=customer.id,
        subject="Password reset issue in the account login",
        description="The password reset form returns an error during login.",
        category="technical",
        priority="medium",
        status="resolved",
        sentiment="negative",
        assigned_department="technical_support",
        created_at=now - timedelta(days=20),
        resolved_at=now - timedelta(days=20) + timedelta(hours=3),
    )
    db_session.add_all([*recent, previous])
    db_session.flush()

    report = CustomerProblemDiscoveryService().analyze(
        db_session,
        days=90,
        min_cluster_size=2,
        now=now,
    )

    assert report.observed.total_tickets == 5
    assert report.observed.category_distribution["technical"] == 5
    assert report.recurring_problems
    assert all(pattern.is_inferred for pattern in report.recurring_problems)
    assert any(len(pattern.ticket_ids) >= 4 for pattern in report.recurring_problems)
    assert report.emerging_categories[0].category == "technical"
    assert report.emerging_categories[0].recent_count == 4
    assert report.emerging_categories[0].previous_count == 1


def test_reply_generation_redacts_direct_identifiers_and_requires_approval(
    db_session,
):
    customer = CustomerRepository.create(
        db_session,
        "Alex Synthetic",
        "alex.synthetic@example.test",
        "Synthetic Works",
    )
    ticket = TicketRepository.create(
        db_session,
        customer.id,
        "Refund question for alex.synthetic@example.test",
        "Please call 555-123-4567, Alex Synthetic, about the refund.",
    )
    ConversationRepository.create(
        db_session,
        ticket.id,
        "customer",
        "I am Alex Synthetic; reach me at alex.synthetic@example.test.",
    )
    rag = FakeRAG()
    provider = FakeProvider(
        "Thanks for reaching out. The guide describes a 30-day window."
    )
    service = ReplyDraftService(rag, provider)

    draft = service.generate(db_session, ticket.id, ReplyTone.FRIENDLY)

    assert draft.requires_human_approval and not draft.approved
    assert draft.tone is ReplyTone.FRIENDLY
    assert draft.sources[0].label == "returns.pdf, p. 2"
    assert rag.question is not None
    assert "alex.synthetic@example.test" not in rag.question
    sent_prompt = provider.prompts[0][1].casefold()
    assert "alex.synthetic@example.test" not in sent_prompt
    assert "alex synthetic" not in sent_prompt
    assert "555-123-4567" not in sent_prompt

    approved = service.approve(draft, "agent-7")
    edited = service.edit(approved, "I will review the refund question and follow up.")
    assert approved.approved and approved.approved_by == "agent-7"
    assert edited.text.startswith("I will review")
    assert not edited.approved and edited.approved_by is None
    assert not hasattr(service, "send")
    assert ConversationRepository.count_by_ticket(db_session, ticket.id) == 1

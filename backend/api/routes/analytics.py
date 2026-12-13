"""Dashboard and business analytics endpoints."""

from fastapi import APIRouter, Depends, Query
from fastapi.encoders import jsonable_encoder
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ai_engine.analytics import (
    BusinessAnalyticsService,
    CustomerProblemDiscoveryService,
)
from backend.api.serializers import ticket_list_item
from backend.dependencies.runtime import get_db
from backend.schemas.application import (
    BusinessAnalyticsRead,
    DashboardResponse,
    ProblemDiscoveryRead,
)
from database.models import Customer, Ticket
from database.repositories.ticket_repository import TicketRepository

router = APIRouter(tags=["analytics"])


@router.get("/dashboard", response_model=DashboardResponse)
def dashboard(db: Session = Depends(get_db)) -> DashboardResponse:
    """Return dashboard KPIs, actual recent tickets, and inferred problems."""

    analytics = BusinessAnalyticsService.analyze(db)
    discovery = CustomerProblemDiscoveryService().analyze(db, days=90)
    high_priority_count = int(
        db.scalar(
            select(func.count())
            .select_from(Ticket)
            .where(Ticket.priority.in_(("high", "urgent")))
        )
        or 0
    )
    demo_data_present = bool(
        db.scalar(
            select(func.count())
            .select_from(Customer)
            .where(Customer.email.like("%@example.test"))
        )
    )
    recent = TicketRepository.list_all(db, limit=6)
    return DashboardResponse(
        metrics=BusinessAnalyticsRead.model_validate(jsonable_encoder(analytics)),
        high_priority_tickets=high_priority_count,
        recent_tickets=[ticket_list_item(ticket) for ticket in recent],
        emerging_problems=[
            {
                "representative_terms": list(problem.representative_terms),
                "ticket_ids": list(problem.ticket_ids),
                "confidence": problem.confidence,
                "is_inferred": True,
            }
            for problem in discovery.recurring_problems
        ],
        emerging_categories=jsonable_encoder(discovery.emerging_categories),
        demo_data_present=demo_data_present,
    )


@router.get("/analytics", response_model=ProblemDiscoveryRead)
def business_analytics(
    days: int = Query(default=90, ge=1, le=3650),
    db: Session = Depends(get_db),
) -> ProblemDiscoveryRead:
    """Return observed business metrics and separately labeled inferences."""

    report = CustomerProblemDiscoveryService().analyze(db, days=days)
    return ProblemDiscoveryRead.model_validate(jsonable_encoder(report))

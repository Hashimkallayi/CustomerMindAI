"""Database operations for customer records."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import Customer
from database.validation import (
    clean_required_text,
    normalize_email,
    validate_pagination,
)


class CustomerRepository:
    """Encapsulate customer database operations."""

    @staticmethod
    def create(
        db: Session,
        name: str,
        email: str,
        company: str | None = None,
    ) -> Customer:
        """Create and persist a customer."""

        name = clean_required_text(name, "Name", 150)
        email = normalize_email(email)
        if company is not None:
            company = company.strip() or None
            if company is not None:
                company = clean_required_text(company, "Company", 150)

        customer = Customer(
            name=name,
            email=email,
            company=company,
        )

        db.add(customer)
        db.flush()
        return customer

    @staticmethod
    def get_by_id(db: Session, customer_id: int) -> Customer | None:
        """Retrieve a customer by ID."""

        return db.get(Customer, customer_id)

    @staticmethod
    def get_by_email(db: Session, email: str) -> Customer | None:
        """Retrieve a customer by email."""

        statement = select(Customer).where(Customer.email == normalize_email(email))
        return db.scalar(statement)

    @staticmethod
    def list_all(
        db: Session,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Customer]:
        """Return customers ordered by newest first."""

        validate_pagination(limit, offset)
        statement = (
            select(Customer)
            .order_by(Customer.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(db.scalars(statement).all())

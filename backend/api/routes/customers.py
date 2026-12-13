"""Customer endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.dependencies.runtime import get_db
from backend.schemas.application import CustomerListItem
from backend.schemas.customer import CustomerCreate, CustomerRead
from database.repositories.customer_repository import CustomerRepository

router = APIRouter(prefix="/customers", tags=["customers"])


def _customer_response(customer) -> CustomerListItem:
    """Serialize a customer with a reserved-domain synthetic-data marker."""

    data = CustomerRead.model_validate(customer).model_dump()
    data["is_synthetic"] = customer.email.endswith("@example.test")
    return CustomerListItem.model_validate(data)


@router.get("", response_model=list[CustomerListItem])
def list_customers(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[CustomerListItem]:
    """Return a newest-first page of customer records."""

    customers = CustomerRepository.list_all(db, limit=limit, offset=offset)
    return [_customer_response(customer) for customer in customers]


@router.get("/{customer_id}", response_model=CustomerListItem)
def get_customer(
    customer_id: int,
    db: Session = Depends(get_db),
) -> CustomerListItem:
    """Retrieve one customer or return a structured 404."""

    customer = CustomerRepository.get_by_id(db, customer_id)
    if customer is None:
        raise HTTPException(status_code=404, detail="Customer was not found.")
    return _customer_response(customer)


@router.post("", response_model=CustomerRead, status_code=201)
def create_customer(
    payload: CustomerCreate,
    db: Session = Depends(get_db),
) -> CustomerRead:
    """Validate and create a customer."""

    try:
        customer = CustomerRepository.create(
            db,
            payload.name,
            payload.email,
            payload.company,
        )
        db.commit()
        db.refresh(customer)
    except IntegrityError as error:
        db.rollback()
        raise HTTPException(
            status_code=409,
            detail="A customer with this email already exists.",
        ) from error
    return CustomerRead.model_validate(customer)

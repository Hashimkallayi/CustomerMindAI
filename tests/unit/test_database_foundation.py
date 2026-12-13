"""Unit tests for database models, repositories, and transactions."""

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.exc import IntegrityError

import database.transaction as transaction_module
from database.connection import create_database_engine
from database.init_db import initialize_database
from database.models import Conversation, Customer, Document, Ticket
from database.repositories.conversation_repository import ConversationRepository
from database.repositories.customer_repository import CustomerRepository
from database.repositories.document_repository import DocumentRepository
from database.repositories.ticket_repository import TicketRepository


def test_sqlite_foreign_keys_are_enabled(database_engine):
    """Project-created SQLite connections enforce foreign keys."""

    with database_engine.connect() as connection:
        assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1


def test_initialization_adds_validation_to_existing_sqlite_tables():
    """Initialization protects legacy tables without rebuilding or dropping them."""

    legacy_engine = create_database_engine("sqlite:///:memory:")
    try:
        with legacy_engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE customers ("
                "id INTEGER PRIMARY KEY, "
                "name VARCHAR(150) NOT NULL, "
                "email VARCHAR(255) NOT NULL UNIQUE, "
                "company VARCHAR(150), "
                "created_at DATETIME NOT NULL)"
            )

        initialize_database(legacy_engine)

        assert inspect(legacy_engine).get_check_constraints("customers") == []
        with legacy_engine.connect() as connection:
            trigger_count = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM sqlite_master "
                "WHERE type = 'trigger' AND tbl_name = 'customers'"
            ).scalar_one()
        assert trigger_count > 0

        with (
            legacy_engine.begin() as connection,
            pytest.raises(IntegrityError, match="Invalid customer name"),
        ):
            connection.exec_driver_sql(
                "INSERT INTO customers (name, email, created_at) "
                "VALUES (' ', 'invalid@example.test', CURRENT_TIMESTAMP)"
            )
    finally:
        legacy_engine.dispose()


def test_initialization_adds_hash_column_to_legacy_document_table():
    legacy_engine = create_database_engine("sqlite:///:memory:")
    try:
        with legacy_engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE documents ("
                "id INTEGER PRIMARY KEY, "
                "filename VARCHAR(255) NOT NULL, "
                "file_type VARCHAR(30) NOT NULL, "
                "status VARCHAR(30) NOT NULL, "
                "chunk_count INTEGER NOT NULL, "
                "error_message TEXT, "
                "uploaded_at DATETIME NOT NULL)"
            )

        initialize_database(legacy_engine)

        columns = {
            column["name"] for column in inspect(legacy_engine).get_columns("documents")
        }
        assert "content_hash" in columns
        assert any(
            index["name"] == "uq_documents_content_hash" and index["unique"]
            for index in inspect(legacy_engine).get_indexes("documents")
        )
    finally:
        legacy_engine.dispose()


def test_initialization_adds_ticket_analysis_metadata_without_losing_rows():
    legacy_engine = create_database_engine("sqlite:///:memory:")
    try:
        with legacy_engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE tickets ("
                "id INTEGER PRIMARY KEY, "
                "subject VARCHAR(250) NOT NULL, "
                "description TEXT NOT NULL, "
                "customer_id INTEGER NOT NULL, "
                "category VARCHAR(100), "
                "priority VARCHAR(20) NOT NULL, "
                "status VARCHAR(30) NOT NULL, "
                "sentiment VARCHAR(30), "
                "assigned_department VARCHAR(100), "
                "created_at DATETIME NOT NULL, "
                "updated_at DATETIME NOT NULL)"
            )
            connection.exec_driver_sql(
                "INSERT INTO tickets "
                "(id, subject, description, customer_id, priority, status, "
                "created_at, updated_at) VALUES "
                "(1, 'Legacy ticket', 'Preserve this record.', 1, 'medium', "
                "'resolved', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )

        initialize_database(legacy_engine)

        columns = {
            column["name"] for column in inspect(legacy_engine).get_columns("tickets")
        }
        assert {
            "category_is_manual",
            "sentiment_is_manual",
            "priority_is_manual",
            "assigned_department_is_manual",
            "analysis_confidence",
            "resolved_at",
        } <= columns
        with legacy_engine.connect() as connection:
            row = connection.exec_driver_sql(
                "SELECT subject, category_is_manual, analysis_confidence, resolved_at "
                "FROM tickets WHERE id = 1"
            ).one()
        assert tuple(row) == ("Legacy ticket", 0, None, None)
    finally:
        legacy_engine.dispose()


def test_customer_ticket_conversation_relationships_and_cascades(db_session):
    customer = CustomerRepository.create(
        db_session, "  Sam Rivera  ", " SAM@example.test ", "Example Studio"
    )
    ticket = TicketRepository.create(
        db_session, customer.id, "  Login issue  ", "  Unable to sign in.  "
    )
    message = ConversationRepository.create(
        db_session, ticket.id, "customer", "  Sign-in fails on the settings page.  "
    )
    db_session.flush()

    assert customer.name == "Sam Rivera"
    assert customer.email == "sam@example.test"
    assert ticket.customer is customer
    assert customer.tickets == [ticket]
    assert ticket.conversations == [message]
    assert ConversationRepository.count_by_ticket(db_session, ticket.id) == 1

    db_session.delete(customer)
    db_session.flush()
    assert db_session.get(Ticket, ticket.id) is None
    assert db_session.get(Conversation, message.id) is None


def test_database_constraints_reject_invalid_relationship_and_values(db_session):
    db_session.add(
        Ticket(
            customer_id=987654,
            subject="Missing customer",
            description="This must be rejected by the foreign key.",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    customer = CustomerRepository.create(
        db_session, "Jordan Chen", "jordan@example.test"
    )
    db_session.add(
        Ticket(
            customer_id=customer.id,
            subject="Invalid priority",
            description="This must fail its database check constraint.",
            priority="impossible",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


@pytest.mark.parametrize(
    ("name", "email"),
    [
        (" ", "valid@example.test"),
        ("Valid Name", "not-an-email"),
        ("Valid Name", "valid @example.test"),
    ],
)
def test_customer_repository_rejects_invalid_input(db_session, name, email):
    with pytest.raises(ValueError):
        CustomerRepository.create(db_session, name, email)


def test_customer_repository_rejects_duplicate_email(db_session):
    CustomerRepository.create(db_session, "First Customer", "same@example.test")

    with pytest.raises(IntegrityError):
        CustomerRepository.create(db_session, "Second Customer", "SAME@example.test")
    db_session.rollback()


def test_ticket_and_conversation_repositories_validate_input(db_session):
    with pytest.raises(ValueError, match="Subject"):
        TicketRepository.create(db_session, 1, " ", "Description")
    with pytest.raises(ValueError, match="Sender type"):
        ConversationRepository.create(db_session, 1, "system", "Message")
    with pytest.raises(ValueError, match="Limit"):
        TicketRepository.list_all(db_session, limit=-1)


def test_analysis_repository_updates_only_known_values(db_session):
    customer = CustomerRepository.create(
        db_session, "Avery Brooks", "avery@example.test"
    )
    ticket = TicketRepository.create(
        db_session, customer.id, "Invoice question", "Please clarify this charge."
    )

    updated = TicketRepository.update_analysis(
        db_session,
        ticket.id,
        "billing",
        "neutral",
        "high",
        "billing",
    )
    assert updated is not None
    assert (updated.category, updated.sentiment, updated.priority) == (
        "billing",
        "neutral",
        "high",
    )
    with pytest.raises(ValueError, match="Category"):
        TicketRepository.update_analysis(
            db_session, ticket.id, "made-up", "neutral", "high", "billing"
        )


def test_analysis_repository_preserves_manual_fields_and_tracks_confidence(db_session):
    customer = CustomerRepository.create(
        db_session, "Override Example", "override@example.test"
    )
    ticket = TicketRepository.create(
        db_session, customer.id, "Invoice issue", "The invoice is unclear."
    )
    TicketRepository.set_human_override(db_session, ticket.id, "category", "product")
    TicketRepository.set_human_override(db_session, ticket.id, "priority", "urgent")

    updated = TicketRepository.update_analysis(
        db_session,
        ticket.id,
        "billing",
        "negative",
        "low",
        "billing",
        confidence=0.82,
    )

    assert updated is not None
    assert (updated.category, updated.priority) == ("product", "urgent")
    assert updated.sentiment == "negative"
    assert updated.assigned_department == "billing"
    assert updated.analysis_confidence == 0.82
    with pytest.raises(ValueError, match="confidence"):
        TicketRepository.update_analysis(
            db_session,
            ticket.id,
            "billing",
            "neutral",
            "medium",
            "billing",
            confidence=1.2,
        )

    cleared = TicketRepository.set_human_override(
        db_session, ticket.id, "category", None, enabled=False
    )
    assert cleared is not None and not cleared.category_is_manual


def test_ticket_status_updates_resolution_timestamp(db_session):
    customer = CustomerRepository.create(
        db_session, "Resolution Example", "resolution@example.test"
    )
    ticket = TicketRepository.create(
        db_session, customer.id, "Status update", "Track resolution time."
    )

    resolved = TicketRepository.update_status(db_session, ticket.id, "resolved")
    assert resolved is not None and resolved.resolved_at is not None
    original_timestamp = resolved.resolved_at
    closed = TicketRepository.update_status(db_session, ticket.id, "closed")
    assert closed is not None and closed.resolved_at == original_timestamp
    reopened = TicketRepository.update_status(db_session, ticket.id, "open")
    assert reopened is not None and reopened.resolved_at is None


def test_document_repository_validation_and_persistence(db_session):
    with pytest.raises(ValueError, match="Filename"):
        DocumentRepository.create(db_session, " ", "pdf")

    document = DocumentRepository.create(db_session, "Guide.PDF", " PDF ")
    assert document.file_type == "pdf"
    assert DocumentRepository.update_status(
        db_session, document.id, "indexed", chunk_count=4
    )
    assert document.status == "indexed"
    assert document.chunk_count == 4
    with pytest.raises(ValueError, match="Chunk count"):
        DocumentRepository.update_status(
            db_session, document.id, "failed", chunk_count=-1
        )
    assert db_session.scalar(select(Document).where(Document.id == document.id))


def test_transaction_manager_commits_and_closes(monkeypatch, session_factory):
    monkeypatch.setattr(transaction_module, "SessionLocal", session_factory)

    with transaction_module.session_scope() as session:
        customer = CustomerRepository.create(
            session, "Casey Reed", "casey@example.test"
        )
        customer_id = customer.id

    with session_factory() as verification_session:
        assert verification_session.get(Customer, customer_id) is not None


def test_transaction_manager_rolls_back_and_reraises(monkeypatch, session_factory):
    monkeypatch.setattr(transaction_module, "SessionLocal", session_factory)

    with (
        pytest.raises(RuntimeError, match="abort transaction"),
        transaction_module.session_scope() as session,
    ):
        CustomerRepository.create(session, "Riley Diaz", "riley@example.test")
        raise RuntimeError("abort transaction")

    with session_factory() as verification_session:
        assert verification_session.scalar(select(Customer)) is None


def test_transaction_manager_rolls_back_when_commit_fails(monkeypatch, session_factory):
    monkeypatch.setattr(transaction_module, "SessionLocal", session_factory)

    with (
        pytest.raises(IntegrityError),
        transaction_module.session_scope() as session,
    ):
        session.add_all(
            [
                Customer(name="One", email="duplicate@example.test"),
                Customer(name="Two", email="duplicate@example.test"),
            ]
        )

    with session_factory() as verification_session:
        assert verification_session.scalar(select(Customer)) is None

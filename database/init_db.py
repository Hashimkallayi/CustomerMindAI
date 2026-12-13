"""Database initialization utilities."""

import logging

from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from database import models  # noqa: F401
from database.connection import Base, engine

logger = logging.getLogger(__name__)

_SQLITE_VALIDATION_RULES = (
    (
        "customers",
        ("NEW.name IS NULL OR length(trim(NEW.name)) = 0 OR length(NEW.name) > 150"),
        "Invalid customer name",
    ),
    (
        "customers",
        ("NEW.email IS NULL OR length(trim(NEW.email)) = 0 OR length(NEW.email) > 255"),
        "Invalid customer email",
    ),
    (
        "tickets",
        (
            "NEW.subject IS NULL OR length(trim(NEW.subject)) = 0 "
            "OR length(NEW.subject) > 250"
        ),
        "Invalid ticket subject",
    ),
    (
        "tickets",
        "NEW.description IS NULL OR length(trim(NEW.description)) = 0",
        "Invalid ticket description",
    ),
    (
        "tickets",
        "NEW.priority NOT IN ('low', 'medium', 'high', 'urgent')",
        "Invalid ticket priority",
    ),
    (
        "tickets",
        "NEW.status NOT IN ('open', 'in_progress', 'resolved', 'closed')",
        "Invalid ticket status",
    ),
    (
        "tickets",
        (
            "NEW.category IS NOT NULL AND NEW.category NOT IN "
            "('account', 'billing', 'product', 'shipping', 'technical', 'other')"
        ),
        "Invalid ticket category",
    ),
    (
        "tickets",
        (
            "NEW.sentiment IS NOT NULL AND NEW.sentiment NOT IN "
            "('positive', 'neutral', 'negative')"
        ),
        "Invalid ticket sentiment",
    ),
    (
        "tickets",
        (
            "NEW.assigned_department IS NOT NULL AND NEW.assigned_department NOT IN "
            "('billing', 'customer_success', 'support', 'technical_support')"
        ),
        "Invalid ticket department",
    ),
    (
        "conversations",
        "NEW.sender_type NOT IN ('customer', 'agent', 'ai')",
        "Invalid conversation sender",
    ),
    (
        "conversations",
        "NEW.message IS NULL OR length(trim(NEW.message)) = 0",
        "Invalid conversation message",
    ),
    (
        "documents",
        (
            "NEW.filename IS NULL OR length(trim(NEW.filename)) = 0 "
            "OR length(NEW.filename) > 255"
        ),
        "Invalid document filename",
    ),
    (
        "documents",
        (
            "NEW.file_type IS NULL OR length(trim(NEW.file_type)) = 0 "
            "OR length(NEW.file_type) > 30"
        ),
        "Invalid document file type",
    ),
    (
        "documents",
        "NEW.status NOT IN ('pending', 'processing', 'indexed', 'failed')",
        "Invalid document status",
    ),
    (
        "documents",
        "NEW.chunk_count < 0",
        "Invalid document chunk count",
    ),
    (
        "documents",
        "NEW.content_hash IS NOT NULL AND length(NEW.content_hash) <> 64",
        "Invalid document content hash",
    ),
    (
        "tickets",
        "NEW.category_is_manual NOT IN (0, 1)",
        "Invalid category override flag",
    ),
    (
        "tickets",
        "NEW.sentiment_is_manual NOT IN (0, 1)",
        "Invalid sentiment override flag",
    ),
    (
        "tickets",
        "NEW.priority_is_manual NOT IN (0, 1)",
        "Invalid priority override flag",
    ),
    (
        "tickets",
        "NEW.assigned_department_is_manual NOT IN (0, 1)",
        "Invalid department override flag",
    ),
    (
        "tickets",
        (
            "NEW.analysis_confidence IS NOT NULL AND "
            "(NEW.analysis_confidence < 0 OR NEW.analysis_confidence > 1)"
        ),
        "Invalid ticket analysis confidence",
    ),
)


def _upgrade_sqlite_document_hash(database_engine: Engine) -> None:
    """Add the optional content hash to databases created before Stage 2."""

    inspector = inspect(database_engine)
    if "documents" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("documents")}
    with database_engine.begin() as connection:
        if "content_hash" not in columns:
            connection.exec_driver_sql(
                "ALTER TABLE documents ADD COLUMN content_hash VARCHAR(64)"
            )
        connection.exec_driver_sql(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_content_hash "
            "ON documents (content_hash)"
        )


def _upgrade_sqlite_ticket_analysis(database_engine: Engine) -> None:
    """Add Stage 3 analysis and resolution metadata without rebuilding tickets."""

    inspector = inspect(database_engine)
    if "tickets" not in inspector.get_table_names():
        return
    columns = {column["name"] for column in inspector.get_columns("tickets")}
    additions = {
        "category_is_manual": "BOOLEAN NOT NULL DEFAULT 0",
        "sentiment_is_manual": "BOOLEAN NOT NULL DEFAULT 0",
        "priority_is_manual": "BOOLEAN NOT NULL DEFAULT 0",
        "assigned_department_is_manual": "BOOLEAN NOT NULL DEFAULT 0",
        "analysis_confidence": "FLOAT",
        "resolved_at": "DATETIME",
    }
    with database_engine.begin() as connection:
        for column_name, column_definition in additions.items():
            if column_name not in columns:
                connection.exec_driver_sql(
                    f"ALTER TABLE tickets ADD COLUMN {column_name} {column_definition}"
                )


def _install_sqlite_validation_triggers(database_engine: Engine) -> None:
    """Add non-destructive validation triggers to pre-existing SQLite tables."""

    with database_engine.begin() as connection:
        for rule_number, (table, condition, message) in enumerate(
            _SQLITE_VALIDATION_RULES
        ):
            for action in ("INSERT", "UPDATE"):
                trigger_name = f"trg_{table}_validate_{rule_number}_{action.lower()}"
                connection.exec_driver_sql(
                    f"CREATE TRIGGER IF NOT EXISTS {trigger_name} "
                    f"BEFORE {action} ON {table} "
                    f"WHEN ({condition}) "
                    f"BEGIN SELECT RAISE(ABORT, '{message}'); END"
                )


def initialize_database(database_engine: Engine = engine) -> None:
    """Create all registered database tables without altering existing data."""

    if database_engine.dialect.name == "sqlite":
        _upgrade_sqlite_document_hash(database_engine)
        _upgrade_sqlite_ticket_analysis(database_engine)
    Base.metadata.create_all(bind=database_engine)
    if database_engine.dialect.name == "sqlite":
        _install_sqlite_validation_triggers(database_engine)
    logger.info("Database initialization completed successfully.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    initialize_database()
    print("CustomerMind AI database initialized successfully.")

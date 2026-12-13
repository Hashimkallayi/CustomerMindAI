"""Shared fixtures for database and schema tests."""

import pytest
from sqlalchemy.orm import Session, sessionmaker

from database import models  # noqa: F401
from database.connection import Base, create_database_engine


@pytest.fixture
def database_engine():
    """Provide an isolated SQLite database with project connection settings."""

    test_engine = create_database_engine("sqlite:///:memory:")
    Base.metadata.create_all(test_engine)
    try:
        yield test_engine
    finally:
        test_engine.dispose()


@pytest.fixture
def session_factory(database_engine) -> sessionmaker[Session]:
    """Provide a session factory bound to the isolated test database."""

    return sessionmaker(
        bind=database_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


@pytest.fixture
def db_session(session_factory) -> Session:
    """Provide a database session and roll back uncommitted test changes."""

    session = session_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()

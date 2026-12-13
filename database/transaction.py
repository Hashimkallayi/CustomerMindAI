"""Reusable database transaction management."""

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy.orm import Session

from database.connection import SessionLocal


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Provide a transactional database session."""

    session = SessionLocal()

    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()

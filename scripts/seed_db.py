"""CLI for initializing and seeding a development SQLite database."""

import argparse
import logging

from backend.config import get_settings
from database.init_db import initialize_database
from database.seed import seed_synthetic_data
from database.transaction import session_scope


def main() -> None:
    """Initialize the development database and add synthetic records."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=12)
    parser.add_argument("--tickets-per-customer", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if not 1 <= args.customers <= 1000:
        parser.error("--customers must be between 1 and 1000.")
    if not 1 <= args.tickets_per_customer <= 20:
        parser.error("--tickets-per-customer must be between 1 and 20.")

    settings = get_settings()
    if settings.app_env.lower() not in {"development", "test"}:
        parser.error("Synthetic seeding is permitted only in development or test.")
    if not settings.database_url.startswith("sqlite"):
        parser.error("Synthetic seeding is supported only for SQLite databases.")

    logging.basicConfig(level=logging.INFO)
    initialize_database()
    with session_scope() as session:
        summary = seed_synthetic_data(
            session,
            customer_count=args.customers,
            tickets_per_customer=args.tickets_per_customer,
            seed=args.seed,
        )

    print(
        "Synthetic seed complete: "
        f"{summary.customers} customers, {summary.tickets} tickets, "
        f"{summary.conversations} conversations added."
    )


if __name__ == "__main__":
    main()

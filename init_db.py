"""Initialize the LegalEase AI database, ensure schema compatibility, and seed demo data."""

from sqlalchemy import inspect, text

from database import Base, engine, ensure_sqlite_schema
from main import seed_demo_lawyers


def init_database() -> dict[str, int]:
    """Create all tables, apply SQLite column migrations, seed demo lawyers, and return row counts."""
    Base.metadata.create_all(bind=engine)
    ensure_sqlite_schema(engine)
    seed_demo_lawyers()

    inspector = inspect(engine)
    counts: dict[str, int] = {}
    with engine.connect() as connection:
        for table_name in sorted(inspector.get_table_names()):
            count = connection.execute(text(f'SELECT COUNT(*) FROM "{table_name}"')).scalar_one()
            counts[table_name] = int(count)
    return counts


if __name__ == "__main__":
    table_counts = init_database()
    print(f"Database initialized: {engine.url}")
    for table_name, count in table_counts.items():
        print(f"  - {table_name}: {count} rows")

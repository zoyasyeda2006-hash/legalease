import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker


BACKEND_DIR = Path(__file__).resolve().parent
load_dotenv(BACKEND_DIR / ".env")
load_dotenv(BACKEND_DIR.parent / ".env")

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(BACKEND_DIR / 'legalease.db').as_posix()}")
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_sqlite_schema(target_engine=None) -> None:
    schema_engine = target_engine or engine
    if schema_engine.dialect.name != "sqlite":
        return
    required_columns = {
        "conversations": {
            "user_id": "INTEGER NOT NULL DEFAULT 0",
            "workspace_id": "INTEGER",
            "document_id": "INTEGER",
            "title": "VARCHAR(160)",
            "created_at": "DATETIME",
            "updated_at": "DATETIME",
        },
        "messages": {
            "language": "VARCHAR(10)",
        },
        "documents": {
            "user_id": "INTEGER",
            "workspace_id": "INTEGER",
            "filename": "VARCHAR(255)",
            "original_filename": "VARCHAR(255)",
            "stored_filename": "VARCHAR(255)",
            "mime_type": "VARCHAR(100)",
            "size_bytes": "INTEGER",
            "extracted_text": "TEXT",
            "extracted_summary": "TEXT",
            "extraction_method": "VARCHAR(80) NOT NULL DEFAULT 'text extraction'",
            "analysis_status": "VARCHAR(20) NOT NULL DEFAULT 'pending'",
            "analysis_result": "TEXT",
            "analysis_error": "VARCHAR(500)",
            "created_at": "DATETIME",
        },
        "lawyer_profiles": {
            "city": "VARCHAR(100)",
            "state": "VARCHAR(100)",
            "expertise": "VARCHAR(255)",
            "languages": "VARCHAR(255)",
            "consultation_fee": "INTEGER",
            "is_demo": "BOOLEAN",
            "verification_status": "VARCHAR(30)",
        },
        "consultation_bookings": {
            "scheduled_at": "DATETIME",
            "consultation_type": "VARCHAR(30)",
            "case_type": "VARCHAR(50) NOT NULL DEFAULT 'general'",
        },
        "knowledge_chunks": {
            "jurisdiction": "VARCHAR(100) NOT NULL DEFAULT 'India (central)'",
        },
    }
    with schema_engine.begin() as connection:
        for table_name, columns in required_columns.items():
            table_exists = connection.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' AND name=:name"),
                {"name": table_name},
            ).first()
            if not table_exists:
                continue
            existing = {
                row[1]
                for row in connection.execute(text(f"PRAGMA table_info('{table_name}')")).all()
            }
            for column_name, column_type in columns.items():
                if column_name not in existing:
                    connection.execute(
                        text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")
                    )

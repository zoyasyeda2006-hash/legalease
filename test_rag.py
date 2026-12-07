import json
import os
from pathlib import Path

temp_db = Path(__file__).with_name("test_legalease.db")
os.environ["DATABASE_URL"] = f"sqlite:///{temp_db}"
os.environ["ENVIRONMENT"] = "development"

import pytest

from database import Base, SessionLocal, engine
from models import KnowledgeChunk, User
import rag


def setup_function() -> None:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def add_chunk(
    db,
    *,
    source_key: str,
    title: str,
    content: str,
    owner_user_id: int | None,
    source_url: str | None = None,
    document_id: int | None = None,
) -> None:
    db.add(
        KnowledgeChunk(
            owner_user_id=owner_user_id,
            document_id=document_id,
            source_key=source_key,
            source_title=title,
            source_url=source_url,
            source_locator="Page 1",
            verified_on="2026-12-01" if source_url else None,
            content=content,
            embedding_model=rag.EMBEDDING_MODEL,
            embedding=json.dumps({"w:query": 1.0}),
        )
    )


def test_source_ingestion_replaces_old_chunks_for_the_same_official_url(monkeypatch) -> None:
    monkeypatch.setattr(rag, "embed_texts", lambda texts: [{"w:official": 1.0} for _ in texts])
    db = SessionLocal()
    try:
        pages = [("Page 1", "section " * 300)]
        first_count = rag.index_official_source(
            db,
            title="Official statute",
            source_url="https://www.indiacode.nic.in/handle/example",
            verified_on="2026-12-01",
            pages=pages,
        )
        second_count = rag.index_official_source(
            db,
            title="Official statute",
            source_url="https://www.indiacode.nic.in/handle/example",
            verified_on="2026-12-02",
            pages=[("Page 1", "updated official text")],
        )

        assert first_count == 2
        assert second_count == 1
        assert db.query(KnowledgeChunk).count() == 1
        assert db.query(KnowledgeChunk).one().verified_on == "2026-12-02"
    finally:
        db.close()


def test_source_ingestion_rejects_non_official_urls() -> None:
    with pytest.raises(ValueError, match="Indian government or NIC"):
        rag.validate_official_source_url("https://example.com/act.pdf")

    with pytest.raises(ValueError, match="Indian government or NIC"):
        rag.validate_official_source_url("http://www.indiacode.nic.in/act.pdf")


def test_retrieval_returns_public_law_and_only_the_current_users_documents(monkeypatch) -> None:
    monkeypatch.setattr(rag, "embed_texts", lambda texts: [{"w:query": 1.0} for _ in texts])
    db = SessionLocal()
    try:
        alice = User(name="Alice", email="alice-rag@example.com", password_hash="not-used")
        bob = User(name="Bob", email="bob-rag@example.com", password_hash="not-used")
        db.add_all([alice, bob])
        db.flush()
        add_chunk(
            db,
            source_key="public-act",
            title="Official Act",
            content="Public legal passage",
            owner_user_id=None,
            source_url="https://www.indiacode.nic.in/act",
        )
        add_chunk(
            db,
            source_key="alice-doc",
            title="Alice document",
            content="Alice private text",
            owner_user_id=alice.id,
            document_id=10,
        )
        add_chunk(
            db,
            source_key="bob-doc",
            title="Bob document",
            content="Bob confidential text",
            owner_user_id=bob.id,
            document_id=11,
        )
        db.commit()

        legal, private, sources = rag.retrieve_evidence(db, alice.id, "query about law")

        assert "Public legal passage" in legal
        assert "Alice private text" in private
        assert "Bob confidential text" not in legal + private
        assert [source["name"] for source in sources] == ["Official Act"]
    finally:
        db.close()


def test_document_scoped_retrieval_excludes_other_user_documents(monkeypatch) -> None:
    monkeypatch.setattr(rag, "embed_texts", lambda texts: [{"w:query": 1.0} for _ in texts])
    db = SessionLocal()
    try:
        alice = User(name="Alice", email="alice-doc-scope@example.com", password_hash="not-used")
        bob = User(name="Bob", email="bob-doc-scope@example.com", password_hash="not-used")
        db.add_all([alice, bob])
        db.flush()
        add_chunk(
            db,
            source_key="selected-document",
            title="Selected document",
            content="Selected document evidence",
            owner_user_id=alice.id,
            document_id=20,
        )
        add_chunk(
            db,
            source_key="sibling-document",
            title="Another Alice document",
            content="Sibling document evidence",
            owner_user_id=alice.id,
            document_id=21,
        )
        add_chunk(
            db,
            source_key="other-user-document",
            title="Bob document",
            content="Bob confidential evidence",
            owner_user_id=bob.id,
            document_id=22,
        )
        db.commit()

        _, private_context, _ = rag.retrieve_evidence(
            db,
            alice.id,
            "query",
            document_id=20,
        )

        assert "Selected document evidence" in private_context
        assert "Sibling document evidence" not in private_context
        assert "Bob confidential evidence" not in private_context
    finally:
        db.close()


def test_citation_validation_removes_labels_not_present_in_retrieved_sources() -> None:
    cleaned = rag.validate_answer_citations(
        "Supported [S1], fabricated [S3], private [D1], unknown [D2].",
        [{"id": "S1"}],
        "Evidence from the user's file [D1]",
    )

    assert cleaned == "Supported [S1], fabricated , private [D1], unknown ."


def test_sparse_vectors_rank_matching_legal_language_over_unrelated_text() -> None:
    query = rag.embed_texts(["child labor hazardous work"])[0]
    relevant = rag.embed_texts([
        "The Child and Adolescent Labour Act addresses hazardous work for children."
    ])[0]
    unrelated = rag.embed_texts([
        "Rental agreements, landlord duties, and eviction notices."
    ])[0]

    assert rag._cosine_similarity(query, relevant) >= rag.MIN_RELEVANCE_SCORE
    assert rag._cosine_similarity(query, unrelated) < rag.MIN_RELEVANCE_SCORE

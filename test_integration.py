import os
from pathlib import Path

import pytest
from fastapi import HTTPException

temp_db = Path(__file__).with_name("test_legalease.db")
os.environ["DATABASE_URL"] = f"sqlite:///{temp_db}"
os.environ["ENVIRONMENT"] = "development"

from fastapi.testclient import TestClient

from database import Base, engine
import main as main_module
from main import app, rate_buckets, seed_demo_lawyers


client = TestClient(app)


def setup_function() -> None:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    rate_buckets.clear()
    seed_demo_lawyers()


def csrf_headers(test_client: TestClient) -> dict[str, str]:
    response = test_client.get("/api/auth/csrf")
    assert response.status_code == 200
    return {"X-CSRF-Token": response.json()["csrfToken"], "Content-Type": "application/json"}


def register(test_client: TestClient, name: str, email: str) -> None:
    headers = csrf_headers(test_client)
    response = test_client.post(
        "/api/auth/register",
        json={
            "name": name,
            "email": email,
            "password": "StrongPass123!",
            "confirm_password": "StrongPass123!",
        },
        headers=headers,
    )
    assert response.status_code == 201


def test_database_health_status() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["database"] == "connected"
    assert response.json()["backend"] == "running"


def test_text_document_upload_retrieval_and_delete(monkeypatch) -> None:
    register(client, "Document User", "document@example.com")
    csrf = client.get("/api/auth/csrf").json()["csrfToken"]
    monkeypatch.setattr(main_module, "index_private_document", lambda *args, **kwargs: 0)

    uploaded = client.post(
        "/api/documents/upload",
        headers={"X-CSRF-Token": csrf},
        files={"file": ("notes.txt", b"Salary due: Rs. 25,000\nNotice date: 2026-12-01", "text/plain")},
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["id"]
    assert "25,000" in uploaded.json()["extracted_text"]

    listed = client.get("/api/documents")
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    detail = client.get(f"/api/documents/{document_id}")
    assert detail.status_code == 200

    deleted = client.delete(
        f"/api/documents/{document_id}",
        headers={"X-CSRF-Token": csrf},
    )
    assert deleted.status_code == 204
    assert client.get("/api/documents").json() == []


def test_document_cross_user_isolation() -> None:
    alice = TestClient(app)
    bob = TestClient(app)
    register(alice, "Alice Documents", "alice-doc@example.com")
    register(bob, "Bob Documents", "bob-doc@example.com")

    csrf = alice.get("/api/auth/csrf").json()["csrfToken"]
    uploaded = alice.post(
        "/api/documents/upload",
        headers={"X-CSRF-Token": csrf},
        files={"file": ("private.txt", b"Private Alice evidence", "text/plain")},
    )
    document_id = uploaded.json()["id"]
    assert bob.get("/api/documents").json() == []
    assert bob.get(f"/api/documents/{document_id}").status_code == 404


def test_document_analysis_is_saved_and_owner_scoped(monkeypatch) -> None:
    alice = TestClient(app)
    bob = TestClient(app)
    register(alice, "Alice Analysis", "alice-analysis@example.com")
    register(bob, "Bob Analysis", "bob-analysis@example.com")
    monkeypatch.setattr(main_module, "index_private_document", lambda *args, **kwargs: 0)
    uploaded = alice.post(
        "/api/documents/upload",
        headers={"X-CSRF-Token": alice.get("/api/auth/csrf").json()["csrfToken"]},
        files={"file": ("notice.txt", b"Payment due by 2026-12-01 under this notice.", "text/plain")},
    )
    document_id = uploaded.json()["id"]

    async def fake_analysis(**kwargs):
        assert "[D1] Uploaded document: notice.txt" in kwargs["private_context"]
        assert "2026-12-01" in kwargs["private_context"]
        assert kwargs["mode"] == "risk_radar"
        return main_module.AnalysisResult(answer="This notice requests payment by 1 December.")

    monkeypatch.setattr(main_module, "retrieve_chat_evidence", lambda db, user_id, query: ("", "", []))
    monkeypatch.setattr(main_module, "run_legal_analysis", fake_analysis)
    csrf = alice.get("/api/auth/csrf").json()["csrfToken"]
    analyzed = alice.post(
        f"/api/documents/{document_id}/analyze",
        headers={"X-CSRF-Token": csrf},
    )
    assert analyzed.status_code == 200
    assert analyzed.json()["analysis_status"] == "completed"
    assert "requests payment" in analyzed.json()["analysis_result"]
    assert bob.post(
        f"/api/documents/{document_id}/analyze",
        headers={"X-CSRF-Token": bob.get("/api/auth/csrf").json()["csrfToken"]},
    ).status_code == 404
    assert bob.get(f"/api/documents/{document_id}").status_code == 404


def test_document_analysis_provider_failure_is_persisted(monkeypatch) -> None:
    register(client, "Provider Failure", "provider-failure@example.com")
    monkeypatch.setattr(main_module, "index_private_document", lambda *args, **kwargs: 0)
    uploaded = client.post(
        "/api/documents/upload",
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
        files={"file": ("notice.txt", b"An agreement was signed on 2026-01-02.", "text/plain")},
    )
    document_id = uploaded.json()["id"]

    async def fail_analysis(**kwargs):
        raise HTTPException(status_code=503, detail="AI provider is not configured.")

    monkeypatch.setattr(main_module, "retrieve_chat_evidence", lambda db, user_id, query: ("", "", []))
    monkeypatch.setattr(main_module, "run_legal_analysis", fail_analysis)
    response = client.post(
        f"/api/documents/{document_id}/analyze",
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert response.status_code == 503
    detail = client.get(f"/api/documents/{document_id}").json()
    assert detail["analysis_status"] == "failed"
    assert detail["analysis_error"] == "AI provider is not configured."


def test_scanned_pdf_uses_ocr_fallback(tmp_path, monkeypatch) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    pdf = main_module.fitz.open()
    pdf.new_page()
    pdf.save(str(pdf_path))
    pdf.close()
    monkeypatch.setattr(main_module.pytesseract, "image_to_string", lambda image: "OCR extracted legal notice")

    text, method = main_module.extract_document_text(pdf_path, "application/pdf")

    assert text == "OCR extracted legal notice"
    assert method == "OCR + text extraction"


def test_scanned_pdf_without_tesseract_returns_actionable_error(tmp_path, monkeypatch) -> None:
    pdf_path = tmp_path / "scanned-no-ocr.pdf"
    pdf = main_module.fitz.open()
    pdf.new_page()
    pdf.save(str(pdf_path))
    pdf.close()

    def missing_tesseract(image):
        raise main_module.pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(main_module.pytesseract, "image_to_string", missing_tesseract)
    with pytest.raises(HTTPException) as error:
        main_module.extract_document_text(pdf_path, "application/pdf")

    assert error.value.status_code == 503
    assert "Install Tesseract OCR" in error.value.detail


def test_demo_lawyer_search_availability_booking_and_cancel() -> None:
    register(client, "Booking User", "booking@example.com")
    lawyers = client.get("/api/lawyers?city=Bengaluru")
    assert lawyers.status_code == 200
    assert len(lawyers.json()) >= 1
    assert lawyers.json()[0]["is_demo"] is True

    lawyer_id = lawyers.json()[0]["id"]
    availability = client.get(f"/api/lawyers/{lawyer_id}/availability")
    assert availability.status_code == 200
    assert availability.json()["availability_type"] == "clearly labeled demo schedule"
    slots = availability.json()["slots"]
    assert len(slots) >= 1

    csrf = client.get("/api/auth/csrf").json()["csrfToken"]
    booking = client.post(
        "/api/consultations/book",
        headers={"X-CSRF-Token": csrf},
        json={
            "lawyer_id": lawyer_id,
            "scheduled_at": slots[0],
            "consultation_type": "video",
            "case_type": "civil",
        },
    )
    assert booking.status_code == 201
    assert booking.json()["case_type"] == "civil"
    booking_id = booking.json()["id"]

    duplicate = client.post(
        "/api/consultations/book",
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
        json={
            "lawyer_id": lawyer_id,
            "scheduled_at": slots[0],
            "consultation_type": "video",
        },
    )
    assert duplicate.status_code == 409

    cancelled = client.post(
        f"/api/consultations/{booking_id}/cancel",
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"

    my_bookings = client.get("/api/consultations/my-bookings")
    assert my_bookings.status_code == 200
    assert len(my_bookings.json()) == 1
    assert my_bookings.json()[0]["id"] == booking_id


def test_lawyer_search_and_availability_match_selected_case_area() -> None:
    register(client, "Cybercrime User", "cybercrime-user@example.com")
    lawyers = client.get("/api/lawyers?case_type=cybercrime_banking")
    assert lawyers.status_code == 200
    assert len(lawyers.json()) == 1
    lawyer = lawyers.json()[0]
    assert lawyer["is_demo"] is True
    assert "Cybercrime" in lawyer["expertise"]

    availability = client.get(
        f"/api/lawyers/{lawyer['id']}/availability?case_type=cybercrime_banking"
    )
    assert availability.status_code == 200
    assert availability.json()["case_type"] == "cybercrime_banking"
    assert availability.json()["matched_expertise"] == lawyer["expertise"]
    assert availability.json()["slots"]

    unrelated_lawyer_id = client.get("/api/lawyers?case_type=family").json()[0]["id"]
    wrong_case = client.get(
        f"/api/lawyers/{unrelated_lawyer_id}/availability?case_type=cybercrime_banking"
    )
    assert wrong_case.status_code == 409


def test_booking_rejects_slots_outside_availability_window() -> None:
    register(client, "Invalid Slot User", "invalid-slot@example.com")
    lawyer_id = client.get("/api/lawyers?case_type=civil").json()[0]["id"]
    csrf = client.get("/api/auth/csrf").json()["csrfToken"]
    response = client.post(
        "/api/consultations/book",
        headers={"X-CSRF-Token": csrf},
        json={
            "lawyer_id": lawyer_id,
            "scheduled_at": "2027-01-30T10:00:00+00:00",
            "consultation_type": "video",
            "case_type": "civil",
        },
    )
    assert response.status_code == 422


def test_matter_delete_consents_audit_events_and_database_status() -> None:
    alice = TestClient(app)
    bob = TestClient(app)
    register(alice, "Database Alice", "db-alice@example.com")
    register(bob, "Database Bob", "db-bob@example.com")

    alice_csrf = alice.get("/api/auth/csrf").json()["csrfToken"]
    matter = alice.post(
        "/api/matters",
        headers={"X-CSRF-Token": alice_csrf},
        json={"title": "Tenancy deposit", "description": "Landlord withheld security deposit"},
    )
    assert matter.status_code == 201
    matter_id = matter.json()["id"]

    bob_csrf = bob.get("/api/auth/csrf").json()["csrfToken"]
    assert bob.delete(f"/api/matters/{matter_id}", headers={"X-CSRF-Token": bob_csrf}).status_code == 404

    consents = alice.get("/api/privacy/consents")
    assert consents.status_code == 200
    assert len(consents.json()) == 3
    assert all(item["granted"] is False for item in consents.json())

    updated_consents = alice.put(
        "/api/privacy/consents",
        headers={"X-CSRF-Token": alice_csrf},
        json={"purpose": "document_processing", "granted": True},
    )
    assert updated_consents.status_code == 200
    assert any(
        item["purpose"] == "document_processing" and item["granted"] is True
        for item in updated_consents.json()
    )

    events = alice.get("/api/privacy/audit-events")
    assert events.status_code == 200
    event_types = [event["event_type"] for event in events.json()]
    assert "account.register" in event_types
    assert "privacy.consent_updated" in event_types

    db_status = alice.get("/api/workspace/database-status")
    assert db_status.status_code == 200
    status_data = db_status.json()
    assert status_data["status"] == "connected"
    assert "consent_records" in status_data["tables"]
    assert status_data["user_counts"]["matters"] == 1
    assert status_data["user_counts"]["active_consents"] == 1
    assert status_data["shared_counts"]["demo_lawyers"] >= 3

    deleted = alice.delete(f"/api/matters/{matter_id}", headers={"X-CSRF-Token": alice_csrf})
    assert deleted.status_code == 204
    assert alice.get("/api/matters").json() == []

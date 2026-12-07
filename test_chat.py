import os
from pathlib import Path
from types import SimpleNamespace

temp_db = Path(__file__).with_name("test_legalease.db")
os.environ["DATABASE_URL"] = f"sqlite:///{temp_db}"
os.environ["ENVIRONMENT"] = "development"

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main as main_module
from database import Base, engine, ensure_sqlite_schema, get_db
from main import (
    app,
    build_query_context,
    format_official_sources,
    rate_buckets,
    remove_model_source_footer,
)


client = TestClient(app)


def setup_function() -> None:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    rate_buckets.clear()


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


def test_create_conversation_and_store_follow_up_messages(monkeypatch) -> None:
    for key_name in ("LLM_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key_name, raising=False)
    register(client, "Chat User", "chat@example.com")
    headers = csrf_headers(client)

    created = client.post(
        "/api/conversations",
        json={"title": "Salary matter"},
        headers=headers,
    )
    assert created.status_code == 201
    conversation_id = created.json()["id"]

    sent = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "My employer has not paid my salary for two months."},
        headers=headers,
    )
    assert sent.status_code in (502, 503)
    assert "provider" in sent.json()["detail"].lower()

    detail = client.get(f"/api/conversations/{conversation_id}")
    assert detail.status_code == 200
    assert detail.json()["messages"] == []


def test_chat_detects_language_and_persists_it(monkeypatch) -> None:
    register(client, "Multilingual User", "multilingual@example.com")
    created = client.post(
        "/api/conversations",
        json={"title": "Kannada question"},
        headers=csrf_headers(client),
    )
    conversation_id = created.json()["id"]

    async def fake_analysis(**kwargs):
        assert "Answer in Kannada" in kwargs["query_context"]
        return SimpleNamespace(answer="ಕಾನೂನು ಮಾಹಿತಿ.", sources=[])

    monkeypatch.setattr(main_module, "retrieve_chat_evidence", lambda *args, **kwargs: ("", "", []))
    monkeypatch.setattr(main_module, "run_legal_analysis", fake_analysis)
    sent = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "ನನಗೆ ಕಾನೂನು ಸಹಾಯ ಬೇಕು", "language": "auto"},
        headers=csrf_headers(client),
    )

    assert sent.status_code == 200
    assert [message["language"] for message in sent.json()] == ["kn", "kn"]
    detail = client.get(f"/api/conversations/{conversation_id}")
    assert [message["language"] for message in detail.json()["messages"]] == ["kn", "kn"]


def test_chat_recognizes_kannada_name_and_tags_kannada_answer(monkeypatch) -> None:
    register(client, "Kannada Preference", "kannada-preference@example.com")
    created = client.post(
        "/api/conversations",
        json={"title": "Kannada preference"},
        headers=csrf_headers(client),
    )

    async def fake_analysis(**kwargs):
        assert "Answer in Kannada" in kwargs["query_context"]
        return SimpleNamespace(answer="ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ವಿವರಿಸಿ.", sources=[])

    monkeypatch.setattr(main_module, "retrieve_chat_evidence", lambda *args, **kwargs: ("", "", []))
    monkeypatch.setattr(main_module, "run_legal_analysis", fake_analysis)
    sent = client.post(
        f"/api/conversations/{created.json()['id']}/messages",
        json={"content": "kananda", "language": "auto"},
        headers=csrf_headers(client),
    )

    assert sent.status_code == 200
    assert [message["language"] for message in sent.json()] == ["kn", "kn"]


def test_chat_honors_manual_language_override(monkeypatch) -> None:
    register(client, "Language Override", "language-override@example.com")
    created = client.post(
        "/api/conversations",
        json={"title": "Manual language"},
        headers=csrf_headers(client),
    )

    async def fake_analysis(**kwargs):
        assert "Answer in Hindi" in kwargs["query_context"]
        return SimpleNamespace(answer="उत्तर हिंदी में।", sources=[])

    monkeypatch.setattr(main_module, "retrieve_chat_evidence", lambda *args, **kwargs: ("", "", []))
    monkeypatch.setattr(main_module, "run_legal_analysis", fake_analysis)
    sent = client.post(
        f"/api/conversations/{created.json()['id']}/messages",
        json={"content": "Please explain my contract", "language": "hi"},
        headers=csrf_headers(client),
    )
    assert sent.status_code == 200
    assert [message["language"] for message in sent.json()] == ["hi", "hi"]


def test_assistant_language_metadata_matches_generated_script(monkeypatch) -> None:
    register(client, "Answer Language", "answer-language@example.com")
    created = client.post(
        "/api/conversations",
        json={"title": "Generated language"},
        headers=csrf_headers(client),
    )

    async def fake_analysis(**kwargs):
        return SimpleNamespace(answer="ನಿಮ್ಮ ಪ್ರಶ್ನೆಯನ್ನು ವಿವರಿಸಿ.", sources=[])

    monkeypatch.setattr(main_module, "retrieve_chat_evidence", lambda *args, **kwargs: ("", "", []))
    monkeypatch.setattr(main_module, "run_legal_analysis", fake_analysis)
    sent = client.post(
        f"/api/conversations/{created.json()['id']}/messages",
        json={"content": "I need help", "language": "en"},
        headers=csrf_headers(client),
    )

    assert sent.status_code == 200
    assert [message["language"] for message in sent.json()] == ["en", "kn"]


def test_document_chat_persists_followups_and_checks_document_ownership(monkeypatch) -> None:
    register(client, "Document Chat Owner", "document-chat-owner@example.com")
    upload = client.post(
        "/api/documents/upload",
        files={"file": ("notice.txt", b"Private contract notice with payment details.", "text/plain")},
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert upload.status_code == 201
    document_id = upload.json()["id"]

    opened = client.post(
        f"/api/documents/{document_id}/conversation",
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert opened.status_code == 200
    conversation_id = opened.json()["id"]
    assert opened.json()["document_id"] == document_id
    assert opened.json()["messages"][0]["content"] == "Uploaded document: notice.txt"

    other_user = TestClient(app)
    register(other_user, "Different User", "document-chat-other@example.com")
    denied = other_user.post(
        f"/api/documents/{document_id}/conversation",
        headers={"X-CSRF-Token": other_user.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert denied.status_code == 404

    def fake_retrieval(db, user_id, question, document_id=None):
        assert document_id == upload.json()["id"]
        return "", "[D1] Selected file excerpt: Private contract notice with payment details.", []

    async def fake_analysis(**kwargs):
        assert "Private contract notice with payment details" in kwargs["private_context"]
        return SimpleNamespace(answer="The selected document mentions payment details.", sources=[])

    monkeypatch.setattr(main_module, "retrieve_chat_evidence", fake_retrieval)
    monkeypatch.setattr(main_module, "run_legal_analysis", fake_analysis)
    answer = client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "What does this document mention about payment?", "language": "en"},
        headers=csrf_headers(client),
    )
    assert answer.status_code == 200
    assert answer.json()[-1]["content"] == "The selected document mentions payment details."
    assert len(client.get(f"/api/conversations/{conversation_id}").json()["messages"]) == 3

    deleted = client.delete(
        f"/api/documents/{document_id}",
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert deleted.status_code == 204
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404


def test_speech_transcription_is_authenticated_and_returns_detected_language(monkeypatch) -> None:
    register(client, "Voice User", "voice@example.com")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"text": "ನನಗೆ ಸಹಾಯ ಬೇಕು", "language": "kannada"}

    class FakeAsyncClient:
        def __init__(self, timeout):
            assert timeout == 90.0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return None

        async def post(self, url, headers, data, files):
            captured.update(url=url, headers=headers, data=data, files=files)
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)
    csrf = client.get("/api/auth/csrf").json()["csrfToken"]
    response = client.post(
        "/api/speech/transcribe",
        data={"language": "auto"},
        files={"file": ("voice.webm", b"sample audio", "audio/webm")},
        headers={"X-CSRF-Token": csrf},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "ನನಗೆ ಸಹಾಯ ಬೇಕು", "detected_language": "kn"}
    assert captured["url"].endswith("/audio/transcriptions")
    assert captured["data"]["model"] == "whisper-large-v3"
    assert "language" not in captured["data"]
    assert captured["headers"]["Authorization"] == "Bearer test-groq-key"

    manual = client.post(
        "/api/speech/transcribe",
        data={"language": "kn"},
        files={"file": ("voice.webm", b"sample audio", "audio/webm")},
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert manual.status_code == 200
    assert captured["data"]["language"] == "kn"


def test_speech_transcription_rejects_anonymous_and_unsupported_audio() -> None:
    anonymous = TestClient(app)
    assert anonymous.post(
        "/api/speech/transcribe",
        files={"file": ("recording.txt", b"not audio", "text/plain")},
    ).status_code == 401

    register(client, "Audio Validation", "audio-validation@example.com")
    response = client.post(
        "/api/speech/transcribe",
        data={"language": "auto"},
        files={"file": ("recording.txt", b"not audio", "text/plain")},
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert response.status_code == 415


def test_speech_transcription_reports_provider_rate_limit_without_provider_details(monkeypatch) -> None:
    register(client, "Voice Rate", "voice-rate@example.com")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")

    class FakeResponse:
        def raise_for_status(self):
            response = main_module.httpx.Response(
                429,
                request=main_module.httpx.Request("POST", "https://provider.invalid"),
            )
            raise main_module.httpx.HTTPStatusError("provider detail", request=response.request, response=response)

    class FakeAsyncClient:
        def __init__(self, timeout):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_value, traceback):
            return None

        async def post(self, url, headers, data, files):
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", FakeAsyncClient)
    response = client.post(
        "/api/speech/transcribe",
        data={"language": "auto"},
        files={"file": ("voice.webm", b"sample audio", "audio/webm")},
        headers={"X-CSRF-Token": client.get("/api/auth/csrf").json()["csrfToken"]},
    )
    assert response.status_code == 502
    assert "rate limit" in response.json()["detail"].lower()
    assert "provider detail" not in response.json()["detail"]


def test_list_history_contains_only_authenticated_users_conversations() -> None:
    alice = TestClient(app)
    bob = TestClient(app)
    register(alice, "Alice Chat", "alice-chat@example.com")
    register(bob, "Bob Chat", "bob-chat@example.com")

    alice_created = alice.post(
        "/api/conversations",
        json={"title": "Alice private chat"},
        headers=csrf_headers(alice),
    )
    assert alice_created.status_code == 201

    bob_list = bob.get("/api/conversations")
    assert bob_list.status_code == 200
    assert bob_list.json() == []


def test_user_cannot_read_or_delete_another_users_conversation() -> None:
    alice = TestClient(app)
    bob = TestClient(app)
    register(alice, "Alice Private", "alice-private@example.com")
    register(bob, "Bob Other", "bob-other@example.com")

    created = alice.post(
        "/api/conversations",
        json={"title": "Private matter"},
        headers=csrf_headers(alice),
    )
    conversation_id = created.json()["id"]

    assert bob.get(f"/api/conversations/{conversation_id}").status_code == 404
    deleted = bob.delete(
        f"/api/conversations/{conversation_id}",
        headers=csrf_headers(bob),
    )
    assert deleted.status_code == 404
    assert alice.get(f"/api/conversations/{conversation_id}").status_code == 200


def test_delete_chat_removes_conversation_and_messages() -> None:
    register(client, "Delete User", "delete-chat@example.com")
    headers = csrf_headers(client)
    created = client.post("/api/conversations", json={"title": "Delete this chat"}, headers=headers)
    conversation_id = created.json()["id"]
    client.post(
        f"/api/conversations/{conversation_id}/messages",
        json={"content": "I need help organizing this issue."},
        headers=headers,
    )

    deleted = client.delete(
        f"/api/conversations/{conversation_id}",
        headers=csrf_headers(client),
    )
    assert deleted.status_code == 204
    assert client.get(f"/api/conversations/{conversation_id}").status_code == 404
    assert client.get("/api/conversations").json() == []


def test_conversation_creation_supports_legacy_required_workspace_column() -> None:
    legacy_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=legacy_engine)
    with legacy_engine.begin() as connection:
        connection.execute(text("DROP TABLE conversations"))
        connection.execute(text(
            "CREATE TABLE conversations ("
            "id INTEGER PRIMARY KEY, "
            "user_id INTEGER NOT NULL, "
            "workspace_id INTEGER NOT NULL, "
            "title VARCHAR(160) NOT NULL, "
            "created_at DATETIME, "
            "updated_at DATETIME)"
        ))
    ensure_sqlite_schema(legacy_engine)

    LegacySession = sessionmaker(autocommit=False, autoflush=False, bind=legacy_engine)

    def override_get_db():
        db = LegacySession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    legacy_client = TestClient(app)
    try:
        register(legacy_client, "Legacy User", "legacy-schema@example.com")
        created = legacy_client.post(
            "/api/conversations",
            json={"title": "Works with existing schema"},
            headers=csrf_headers(legacy_client),
        )
        assert created.status_code == 201
        db = LegacySession()
        try:
            row = db.execute(text(
                "SELECT workspace_id, created_at, updated_at FROM conversations WHERE id=:id"
            ), {"id": created.json()["id"]}).one()
            assert row.workspace_id is not None
            assert row.created_at is not None
            assert row.updated_at is not None
        finally:
            db.close()
    finally:
        app.dependency_overrides.clear()
        legacy_engine.dispose()


def test_child_labour_query_context_asks_for_one_relevant_missing_detail() -> None:
    context = build_query_context("child labour")

    assert "child labour" in context
    assert "Do not name a specific law unless a matching official passage was retrieved" in context
    assert "general explanation or" in context


def test_model_source_footer_is_removed_before_official_sources_are_appended() -> None:
    answer = "In brief, this depends on the facts.\n\nOfficial references:\n- [India Code](https://www.indiacode.nic.in/)"

    cleaned = remove_model_source_footer(answer)

    assert cleaned == "In brief, this depends on the facts."
    formatted = format_official_sources([{
        "id": "S1",
        "name": "India Code",
        "url": "https://www.indiacode.nic.in/",
        "locators": ["Page 2"],
        "verified_on": "2026-12-01",
    }])
    assert formatted.count("India Code") == 1
    assert "[S1]" in formatted


def test_chat_uses_retrieved_passages_and_only_emits_valid_source_citations(monkeypatch) -> None:
    register(client, "RAG User", "rag-user@example.com")
    headers = csrf_headers(client)
    captured_request = {}
    source = {
        "id": "S1",
        "name": "Official Act",
        "url": "https://www.indiacode.nic.in/handle/example",
        "verified_on": "2026-12-01",
        "locators": ["Page 4"],
    }

    monkeypatch.setattr(
        main_module,
        "retrieve_chat_evidence",
        lambda db, user_id, question, document_id=None: ("[S1] Official Act: indexed passage text", "", [source]),
    )
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "test-key-not-a-secret")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {
                        "content": "The retrieved rule applies to these facts [S1] [S9].\n\nOfficial references:\n- invented link"
                    }
                }]
            }

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, headers, json):
            captured_request.update(json)
            return FakeResponse()

    monkeypatch.setattr(main_module.httpx, "AsyncClient", lambda **kwargs: FakeAsyncClient())
    response = client.post(
        "/api/chat",
        json={"message": "What does this rule say?"},
        headers=headers,
    )

    assert response.status_code == 200
    answer = response.json()["message"]
    assert "[S1]" in answer
    assert "[S9]" not in answer
    assert answer.count("Official source passages retrieved:") == 1
    assert "https://www.indiacode.nic.in/handle/example" in answer
    system_prompt = captured_request["messages"][0]["content"]
    assert "indexed passage text" in system_prompt
    assert "Use only retrieved official passages" in system_prompt


def test_ai_council_mode_runs_specialist_and_chief_through_chat_api(monkeypatch) -> None:
    register(client, "Council User", "council-user@example.com")
    headers = csrf_headers(client)
    calls = []
    response_formats = []
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "test-key-not-a-secret")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")

    class FakeResponse:
        def __init__(self, content):
            self.content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": self.content}}]}

    class FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, headers, json):
            system_prompt = json["messages"][0]["content"]
            calls.append(system_prompt)
            response_formats.append(json.get("response_format"))
            if "Counterargument Analysis Agent" in system_prompt:
                return FakeResponse(
                    '{"issue":"","jurisdiction":"","summary":"The other party may dispute the facts.",'
                    '"documented_facts":[],"reported_claims":[],"hypothetical_arguments":["They may dispute delivery."],'
                    '"missing_facts":[],"conflicts":[],"citations":[],"next_question":""}'
                )
            return FakeResponse("Here is a balanced summary.")

    monkeypatch.setattr(main_module.httpx, "AsyncClient", lambda **kwargs: FakeAsyncClient())
    response = client.post(
        "/api/chat",
        headers=headers,
        json={
            "message": "My employer sent a contract notice and claims damages after I paid an invoice. What should I do?",
            "mode": "council",
            "explanation_mode": "detailed",
        },
    )

    assert response.status_code == 200
    assert len(calls) == 2
    assert "Counterargument Analysis Agent" in calls[0]
    assert any(
        response_format
        and response_format.get("type") == "json_schema"
        and response_format["json_schema"]["strict"] is True
        for response_format in response_formats
    )
    answer = response.json()["message"]
    assert "Here is a balanced summary." in answer
    assert "Counterargument analysis" in answer
    assert "Chief synthesis" in answer


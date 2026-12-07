import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

temp_db = Path(__file__).with_name("test_legalease.db")
os.environ["DATABASE_URL"] = f"sqlite:///{temp_db}"
os.environ["ENVIRONMENT"] = "development"

from fastapi.testclient import TestClient
from jose import jwt
from database import Base, engine
from sqlalchemy import select
from database import SessionLocal
from models import User
from main import (
    app,
    JWT_SECRET,
    JWT_ALGORITHM,
    rate_buckets,
    SESSION_COOKIE,
)


client = TestClient(app)


def setup_function() -> None:
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    rate_buckets.clear()


def get_csrf(test_client: TestClient) -> str:
    response = test_client.get("/api/auth/csrf")
    assert response.status_code == 200
    return response.json()["csrfToken"]


def register(test_client: TestClient, name: str, email: str, password: str = "StrongPass123!") -> dict:
    csrf = get_csrf(test_client)
    response = test_client.post(
        "/api/auth/register",
        json={
            "name": name,
            "email": email,
            "password": password,
            "confirm_password": password,
        },
        headers={"X-CSRF-Token": csrf},
    )
    return response.json() if response.status_code in (201, 409, 422) else response.json()


def test_successful_registration_and_profile() -> None:
    response = client.post(
        "/api/auth/register",
        json={
            "name": "Alice Example",
            "email": "alice@example.com",
            "password": "StrongPass123!",
            "confirm_password": "StrongPass123!",
        },
        headers={"X-CSRF-Token": get_csrf(client)},
    )
    assert response.status_code == 201
    assert response.json()["user"]["email"] == "alice@example.com"
    assert SESSION_COOKIE in response.cookies
    me = client.get("/api/auth/me")
    assert me.status_code == 200
    profile = client.get("/api/auth/profile")
    assert profile.status_code == 200
    assert profile.json()["preferred_language"] == "auto"


def test_language_preference_is_validated_and_partial_profile_updates_preserve_data() -> None:
    register(client, "Language User", "language@example.com")
    csrf = get_csrf(client)
    initial = client.patch(
        "/api/auth/profile",
        json={"state": "Karnataka", "phone": "1234567890"},
        headers={"X-CSRF-Token": csrf},
    )
    assert initial.status_code == 200

    updated = client.patch(
        "/api/auth/profile",
        json={"preferred_language": "kn"},
        headers={"X-CSRF-Token": get_csrf(client)},
    )
    assert updated.status_code == 200
    assert updated.json() == {
        "preferred_language": "kn",
        "state": "Karnataka",
        "phone": "1234567890",
    }

    invalid = client.patch(
        "/api/auth/profile",
        json={"preferred_language": "xx"},
        headers={"X-CSRF-Token": get_csrf(client)},
    )
    assert invalid.status_code == 422


def test_duplicate_email_registration() -> None:
    register(client, "Alice Example", "duplicate@example.com")
    response = client.post(
        "/api/auth/register",
        json={
            "name": "Other Name",
            "email": "duplicate@example.com",
            "password": "StrongPass123!",
            "confirm_password": "StrongPass123!",
        },
        headers={"X-CSRF-Token": get_csrf(client)},
    )
    assert response.status_code == 409


def test_invalid_email_and_weak_password() -> None:
    csrf = get_csrf(client)
    invalid_email = client.post(
        "/api/auth/register",
        json={
            "name": "Alice Example",
            "email": "not-an-email",
            "password": "StrongPass123!",
            "confirm_password": "StrongPass123!",
        },
        headers={"X-CSRF-Token": csrf},
    )
    weak_password = client.post(
        "/api/auth/register",
        json={
            "name": "Alice Example",
            "email": "alice@example.com",
            "password": "weak",
            "confirm_password": "weak",
        },
        headers={"X-CSRF-Token": get_csrf(client)},
    )
    assert invalid_email.status_code == 422
    assert weak_password.status_code == 422


def test_successful_login_and_incorrect_password() -> None:
    register(client, "Login User", "login@example.com")
    client.post("/api/auth/logout", headers={"X-CSRF-Token": get_csrf(client)})

    csrf = get_csrf(client)
    good = client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "StrongPass123!"},
        headers={"X-CSRF-Token": csrf},
    )
    assert good.status_code == 200
    assert SESSION_COOKIE in good.cookies

    bad = client.post(
        "/api/auth/login",
        json={"email": "login@example.com", "password": "WrongPass123!"},
        headers={"X-CSRF-Token": get_csrf(client)},
    )
    assert bad.status_code == 401


def test_logout_and_expired_session() -> None:
    register(client, "Logout User", "logout@example.com")
    csrf = get_csrf(client)
    logout = client.post("/api/auth/logout", headers={"X-CSRF-Token": csrf})
    assert logout.status_code == 200
    assert client.get("/api/auth/me").status_code == 401

    client.cookies.set(SESSION_COOKIE, "not-a-valid-session")
    assert client.get("/api/auth/me").status_code == 401


def test_unauthenticated_and_authenticated_access() -> None:
    client.cookies.clear()
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/matters").status_code == 401

    register(client, "Authenticated User", "authenticated@example.com")
    assert client.get("/api/auth/me").status_code == 200
    assert client.get("/api/matters").status_code == 200


def test_user_cannot_access_another_users_matter() -> None:
    alice = TestClient(app)
    bob = TestClient(app)
    register(alice, "Alice", "alice-isolation@example.com")
    register(bob, "Bob", "bob-isolation@example.com")

    csrf = get_csrf(alice)
    created = alice.post(
        "/api/matters",
        json={"title": "Private Alice matter"},
        headers={"X-CSRF-Token": csrf},
    )
    assert created.status_code == 201
    matter_id = created.json()["id"]

    assert bob.get("/api/matters").json() == []
    assert bob.get(f"/api/matters/{matter_id}").status_code == 404
    assert alice.get(f"/api/matters/{matter_id}").status_code == 200


def test_confirm_password_must_match() -> None:
    csrf = get_csrf(client)
    response = client.post(
        "/api/auth/register",
        json={
            "name": "Mismatch User",
            "email": "mismatch@example.com",
            "password": "StrongPass123!",
            "confirm_password": "DifferentPass123!",
        },
        headers={"X-CSRF-Token": csrf},
    )
    assert response.status_code == 422


def test_csrf_validation_and_authentication_rate_limit() -> None:
    csrf = get_csrf(client)
    missing_csrf = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "StrongPass123!"},
    )
    assert missing_csrf.status_code == 403

    for _ in range(6):
        response = client.post(
            "/api/auth/login",
            json={"email": "nobody@example.com", "password": "WrongPass123!"},
            headers={"X-CSRF-Token": csrf},
        )
    assert response.status_code == 429


def test_signed_expired_session_is_rejected() -> None:
    expired_token = jwt.encode(
        {
            "sub": "1",
            "csrf": "unused",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=1),
        },
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )
    client.cookies.set(SESSION_COOKIE, expired_token)
    assert client.get("/api/auth/me").status_code == 401


def test_password_is_stored_with_argon2id() -> None:
    register(client, "Hash User", "hash@example.com")
    db = SessionLocal()
    try:
        user = db.scalar(select(User).where(User.email == "hash@example.com"))
        assert user is not None
        assert user.password_hash.startswith("$argon2")
        assert "StrongPass123!" not in user.password_hash
    finally:
        db.close()

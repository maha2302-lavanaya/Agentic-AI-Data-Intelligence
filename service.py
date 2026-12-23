"""Authentication business logic for user registration, login, and demo seeding."""

from __future__ import annotations

from dataclasses import dataclass

from src.auth.security import (
    generate_session_token,
    hash_password,
    validate_email,
    validate_password_strength,
    verify_password,
)
from src.database.models import User
from src.database.repository import DataRepository

DEMO_EMAIL = "demo@agentic-ai.local"
DEMO_PASSWORD = "DemoUser2026!"


@dataclass
class AuthResult:
    ok: bool
    message: str
    user: dict[str, object] | None = None
    session_token: str = ""


def _user_to_dict(user: User) -> dict[str, object]:
    return {
        "id": user.id,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
        "organization": user.organization,
        "created_at": user.created_at.isoformat() if user.created_at else "",
    }


class AuthService:
    """Handles account creation, authentication, and profile updates."""

    def __init__(self, repo: DataRepository | None = None) -> None:
        self.repo = repo or DataRepository()

    def ensure_demo_user(self) -> User:
        existing = self.repo.get_user_by_email(DEMO_EMAIL)
        if existing:
            return existing
        return self.repo.create_user(
            full_name="Arjun Mehta",
            email=DEMO_EMAIL,
            password_hash=hash_password(DEMO_PASSWORD),
            role="admin",
            organization="Apex Intelligence Labs",
        )

    def register(
        self,
        full_name: str,
        email: str,
        password: str,
        confirm_password: str,
        organization: str = "Enterprise Analytics",
    ) -> AuthResult:
        name = (full_name or "").strip()
        if len(name) < 2:
            return AuthResult(False, "Full name must be at least 2 characters.")

        email_ok, email_or_err = validate_email(email)
        if not email_ok:
            return AuthResult(False, email_or_err)

        if password != confirm_password:
            return AuthResult(False, "Passwords do not match.")

        pw_ok, pw_msg = validate_password_strength(password)
        if not pw_ok:
            return AuthResult(False, pw_msg)

        if self.repo.get_user_by_email(email_or_err):
            return AuthResult(False, "An account with this email already exists.")

        user = self.repo.create_user(
            full_name=name,
            email=email_or_err,
            password_hash=hash_password(password),
            role="analyst",
            organization=(organization or "Enterprise Analytics").strip(),
        )
        return AuthResult(
            ok=True,
            message="Account created successfully! Welcome aboard.",
            user=_user_to_dict(user),
            session_token=generate_session_token(),
        )

    def login(self, email: str, password: str) -> AuthResult:
        email_ok, email_or_err = validate_email(email)
        if not email_ok:
            return AuthResult(False, email_or_err)

        if not password:
            return AuthResult(False, "Password is required.")

        user = self.repo.get_user_by_email(email_or_err)
        if not user or not user.is_active:
            return AuthResult(False, "Invalid email or password.")

        if not verify_password(password, user.password_hash):
            return AuthResult(False, "Invalid email or password.")

        self.repo.update_last_login(user.id)
        return AuthResult(
            ok=True,
            message=f"Welcome back, {user.full_name}!",
            user=_user_to_dict(user),
            session_token=generate_session_token(),
        )

    def update_profile(self, user_id: int, full_name: str, organization: str) -> AuthResult:
        name = (full_name or "").strip()
        if len(name) < 2:
            return AuthResult(False, "Full name must be at least 2 characters.")
        updated = self.repo.update_user_profile(user_id, name, organization)
        if not updated:
            return AuthResult(False, "User not found.")
        return AuthResult(True, "Profile updated successfully.", user=_user_to_dict(updated))

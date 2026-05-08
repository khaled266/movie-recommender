"""Small SQLite persistence layer for Cinematek Streamlit accounts.

Stores:
- username + display name
- salted password hash (not the raw password)
- the full Streamlit profile state as JSON

The database file is created automatically beside app.py as cinematek.sqlite3.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "cinematek.sqlite3")
PBKDF2_ITERATIONS = 120_000


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_user_db() -> None:
    """Create the users table if it does not already exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                password_salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                profile_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _hash_password(password: str, salt: bytes | None = None) -> Tuple[str, str]:
    if salt is None:
        salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return (
        base64.b64encode(salt).decode("ascii"),
        base64.b64encode(digest).decode("ascii"),
    )


def verify_user_password(username: str, password: str) -> bool:
    """Return True when the username exists and the password matches."""
    username = username.strip().lower()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT password_salt, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()

    if row is None:
        return False

    salt = base64.b64decode(row["password_salt"].encode("ascii"))
    _, candidate_hash = _hash_password(password, salt)
    return hmac.compare_digest(candidate_hash, row["password_hash"])


def _to_jsonable(value: Any) -> Any:
    """Convert Streamlit profile values into JSON-safe data."""
    # Handle numpy/pandas scalar values without importing numpy as a hard dependency.
    if hasattr(value, "item") and callable(value.item):
        try:
            return _to_jsonable(value.item())
        except Exception:
            pass

    if isinstance(value, datetime):
        return {"__type__": "datetime", "value": value.isoformat()}
    if isinstance(value, set):
        return {"__type__": "set", "value": [_to_jsonable(v) for v in value]}
    if isinstance(value, tuple):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    return value


def _from_jsonable(value: Any) -> Any:
    """Restore datetime and set values after loading profile JSON."""
    if isinstance(value, dict):
        marker = value.get("__type__")
        if marker == "datetime":
            return datetime.fromisoformat(value["value"])
        if marker == "set":
            return set(_from_jsonable(v) for v in value.get("value", []))
        return {k: _from_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_jsonable(v) for v in value]
    return value


def serialize_profile(profile: Dict[str, Any]) -> str:
    # Never save raw password inside profile_json.
    safe_profile = {k: v for k, v in profile.items() if k != "password"}
    return json.dumps(_to_jsonable(safe_profile), ensure_ascii=False)


def deserialize_profile(profile_json: str) -> Dict[str, Any]:
    return _from_jsonable(json.loads(profile_json))


def load_all_profiles() -> Dict[str, Dict[str, Any]]:
    """Load all accounts as the app's st.session_state.users dictionary."""
    init_user_db()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT username, name, profile_json FROM users ORDER BY created_at ASC"
        ).fetchall()

    users: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        profile = deserialize_profile(row["profile_json"])
        profile["username"] = row["username"]
        profile["name"] = profile.get("name") or row["name"]
        users[row["username"]] = profile
    return users


def user_exists(username: str) -> bool:
    username = username.strip().lower()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return row is not None


def create_user(profile: Dict[str, Any], password: str) -> bool:
    """Insert a new user. Returns False if username already exists."""
    init_user_db()
    username = profile["username"].strip().lower()
    if user_exists(username):
        return False

    salt, password_hash = _hash_password(password)
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO users
                (username, name, password_salt, password_hash, profile_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                profile.get("name") or username,
                salt,
                password_hash,
                serialize_profile(profile),
                now,
                now,
            ),
        )
        conn.commit()
    return True


def save_user_profile(profile: Dict[str, Any]) -> None:
    """Persist the latest profile state for an existing user."""
    init_user_db()
    username = profile["username"].strip().lower()
    now = datetime.now().isoformat(timespec="seconds")
    with get_connection() as conn:
        conn.execute(
            """
            UPDATE users
               SET name = ?, profile_json = ?, updated_at = ?
             WHERE username = ?
            """,
            (
                profile.get("name") or username,
                serialize_profile(profile),
                now,
                username,
            ),
        )
        conn.commit()

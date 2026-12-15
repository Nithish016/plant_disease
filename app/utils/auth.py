"""JWT authentication, Gmail credential validation, and role-based user store."""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from functools import wraps

from flask import jsonify, redirect, request, url_for
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import jwt as pyjwt
except ImportError:  # pragma: no cover - fallback when PyJWT is absent
    pyjwt = None

ROLE_FARMER = "farmer"
ROLE_OFFICER = "officer"
VALID_ROLES = {
    ROLE_FARMER: "Farmer",
    ROLE_OFFICER: "Agriculture Officer",
}

GMAIL_PATTERN = re.compile(r"^[a-z0-9._%+-]+@gmail\.com$")
JWT_COOKIE_NAME = "kisan_jwt"
JWT_EXPIRES_HOURS = int(os.environ.get("JWT_EXPIRES_HOURS", "24"))

# Pre-generated Gmail accounts with random passwords for immediate testing locally and after deployment
SEEDED_ACCOUNTS = [
    {
        "name": "Ramesh Kumar",
        "email": "ramesh.kisan2026@gmail.com",
        "password": os.environ.get("SEED_FARMER_1_PASS", "Fm#9xK2!pL7q"),
        "role": ROLE_FARMER,
        "detail": "4.5 Acres • Paddy & Wheat (Telangana)",
    },
    {
        "name": "Anita Devi",
        "email": "anita.farmer.ai@gmail.com",
        "password": os.environ.get("SEED_FARMER_2_PASS", "Kr$4vM8@nW5z"),
        "role": ROLE_FARMER,
        "detail": "3.0 Acres • Cotton & Soybean (Maharashtra)",
    },
    {
        "name": "Dr. Suresh Verma",
        "email": "suresh.agriofficer@gmail.com",
        "password": os.environ.get("SEED_OFFICER_1_PASS", "Ao!7tR3#yB6c"),
        "role": ROLE_OFFICER,
        "detail": "District Agriculture Officer • Soil & Crop Health",
    },
    {
        "name": "Priya Nair",
        "email": "priya.officer.dept@gmail.com",
        "password": os.environ.get("SEED_OFFICER_2_PASS", "Of@5jN9$hD2m"),
        "role": ROLE_OFFICER,
        "detail": "Senior Agronomist • Plant Protection Wing",
    },
]

_FALLBACK_USERS = {}
_ACTIVE_DB_PATH = None


def _get_jwt_secret():
    """Return a deterministic signing secret across workers, preferring env configuration."""
    import config

    return (
        os.environ.get("JWT_SECRET_KEY")
        or getattr(config, "jwt_secret_key", None)
        or "kisan-ai-jwt-2026-default-secret-change-in-prod"
    )


def normalize_gmail(email):
    """Normalize a Gmail address for consistent lookup."""
    return (email or "").strip().lower()


def is_valid_gmail(email):
    """Validate that the given address is a syntactically valid @gmail.com ID."""
    return bool(GMAIL_PATTERN.match(normalize_gmail(email)))


def generate_random_password(length=12):
    """Generate a cryptographically random password containing mixed character classes."""
    length = max(length, 10)
    upper = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    lower = "abcdefghijkmnopqrstuvwxyz"
    digits = "23456789"
    symbols = "!@#$%&*"
    chars = [
        secrets.choice(upper),
        secrets.choice(lower),
        secrets.choice(digits),
        secrets.choice(symbols),
    ]
    pool = upper + lower + digits + symbols
    chars.extend(secrets.choice(pool) for _ in range(length - len(chars)))
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def _resolve_db_path():
    """Pick a writable SQLite path for local runs and deployed containers."""
    global _ACTIVE_DB_PATH
    if _ACTIVE_DB_PATH:
        return _ACTIVE_DB_PATH

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.environ.get("KISAN_USERS_DB"),
        os.path.join(base_dir, "Data", "users.db"),
        os.path.join(os.path.expanduser("~"), ".kisan_ai_users.db"),
        "/tmp/kisan_ai_users.db",
    ]
    for path in candidates:
        if not path:
            continue
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            conn = sqlite3.connect(path)
            conn.execute("CREATE TABLE IF NOT EXISTS _probe (id INTEGER)")
            conn.execute("DROP TABLE _probe")
            conn.commit()
            conn.close()
            _ACTIVE_DB_PATH = path
            return path
        except OSError:
            continue
        except sqlite3.Error:
            continue
    return None


def _seed_memory_store():
    """Ensure seeded accounts exist in the in-memory fallback dictionary."""
    for acct in SEEDED_ACCOUNTS:
        email = normalize_gmail(acct["email"])
        if email not in _FALLBACK_USERS:
            _FALLBACK_USERS[email] = {
                "name": acct["name"],
                "email": email,
                "password_hash": generate_password_hash(acct["password"]),
                "role": acct["role"],
                "detail": acct["detail"],
            }


def init_user_store():
    """Initialize SQLite user storage and seed default Farmer & Agriculture Officer accounts."""
    _seed_memory_store()
    db_path = _resolve_db_path()
    if not db_path:
        return

    try:
        conn = sqlite3.connect(db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                detail TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        now_iso = datetime.now(timezone.utc).isoformat()
        for acct in SEEDED_ACCOUNTS:
            email = normalize_gmail(acct["email"])
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?", (email,)
            ).fetchone()
            if not existing:
                conn.execute(
                    """
                    INSERT INTO users (name, email, password_hash, role, detail, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        acct["name"],
                        email,
                        generate_password_hash(acct["password"]),
                        acct["role"],
                        acct["detail"],
                        now_iso,
                    ),
                )
        conn.commit()
        conn.close()
    except sqlite3.Error:
        pass


def get_user_by_email(email):
    """Fetch a user record by normalized Gmail address."""
    norm = normalize_gmail(email)
    db_path = _resolve_db_path()
    if db_path:
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT name, email, password_hash, role, detail FROM users WHERE email = ?",
                (norm,),
            ).fetchone()
            conn.close()
            if row:
                return dict(row)
        except sqlite3.Error:
            pass
    return _FALLBACK_USERS.get(norm)


def register_user(name, email, password, role, detail=""):
    """Create a new Farmer or Agriculture Officer account after validating inputs."""
    clean_name = (name or "").strip()
    norm_email = normalize_gmail(email)
    clean_role = (role or "").strip().lower()
    clean_detail = (detail or "").strip() or (
        "Registered Farmer" if clean_role == ROLE_FARMER else "Agriculture Department Officer"
    )

    if len(clean_name) < 2:
        return None, "Please enter your full name (at least 2 characters)."
    if not is_valid_gmail(norm_email):
        return None, "Please enter a valid Gmail ID ending with @gmail.com."
    if clean_role not in VALID_ROLES:
        return None, "Invalid role selected. Choose Farmer or Agriculture Officer."
    if not password or len(password) < 8:
        return None, "Password must be at least 8 characters long."
    if get_user_by_email(norm_email):
        return None, "An account with this Gmail ID already exists. Please sign in."

    pw_hash = generate_password_hash(password)
    user_record = {
        "name": clean_name,
        "email": norm_email,
        "password_hash": pw_hash,
        "role": clean_role,
        "detail": clean_detail,
    }
    _FALLBACK_USERS[norm_email] = user_record

    db_path = _resolve_db_path()
    if db_path:
        try:
            conn = sqlite3.connect(db_path)
            conn.execute(
                """
                INSERT INTO users (name, email, password_hash, role, detail, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_name,
                    norm_email,
                    pw_hash,
                    clean_role,
                    clean_detail,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            conn.close()
        except sqlite3.IntegrityError:
            return None, "An account with this Gmail ID already exists. Please sign in."
        except sqlite3.Error:
            pass

    return public_user_dict(user_record), None


def authenticate_user(email, password, expected_role=None):
    """Verify Gmail ID, password, and optional expected role."""
    norm_email = normalize_gmail(email)
    if not is_valid_gmail(norm_email):
        return None, "Please enter a valid Gmail ID ending with @gmail.com."
    if not password:
        return None, "Password is required."

    user = get_user_by_email(norm_email)
    if not user or not check_password_hash(user["password_hash"], password):
        return None, "Invalid Gmail ID or password."

    if expected_role and expected_role in VALID_ROLES and user["role"] != expected_role:
        actual_label = VALID_ROLES.get(user["role"], user["role"])
        expected_label = VALID_ROLES.get(expected_role, expected_role)
        return None, (
            f"This Gmail ID is registered as {actual_label}, not {expected_label}. "
            f"Please switch to the {actual_label} tab."
        )

    return public_user_dict(user), None


def public_user_dict(user):
    """Strip sensitive fields and return public user claims."""
    role = user["role"]
    return {
        "name": user["name"],
        "email": user["email"],
        "role": role,
        "role_label": VALID_ROLES.get(role, role.title()),
        "detail": user.get("detail", ""),
    }


def _b64url_encode(raw_bytes):
    return base64.urlsafe_b64encode(raw_bytes).rstrip(b"=").decode("ascii")


def _b64url_decode(data_str):
    padded = data_str + "=" * (-len(data_str) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def create_jwt_token(user):
    """Create a signed HS256 JWT for an authenticated user."""
    now = datetime.now(timezone.utc)
    exp = now + timedelta(hours=JWT_EXPIRES_HOURS)
    payload = {
        "sub": user["email"],
        "name": user["name"],
        "email": user["email"],
        "role": user["role"],
        "role_label": VALID_ROLES.get(user["role"], user["role"]),
        "detail": user.get("detail", ""),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    secret = _get_jwt_secret()
    if pyjwt is not None:
        token = pyjwt.encode(payload, secret, algorithm="HS256")
        return token.decode("utf-8") if isinstance(token, bytes) else token

    header_b64 = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_jwt_token(token):
    """Verify and decode a signed HS256 JWT, returning claims or None."""
    if not token or not isinstance(token, str):
        return None
    secret = _get_jwt_secret()

    if pyjwt is not None:
        try:
            return pyjwt.decode(token, secret, algorithms=["HS256"])
        except Exception:
            return None

    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if payload.get("exp") and int(payload["exp"]) < int(time.time()):
            return None
        return payload
    except Exception:
        return None


def extract_token_from_request(req=None):
    """Extract JWT from Authorization Bearer header or HttpOnly cookie."""
    req = req or request
    auth_header = req.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip()
    return req.cookies.get(JWT_COOKIE_NAME)


def get_current_user(req=None):
    """Return verified JWT claims for the current request, or None."""
    token = extract_token_from_request(req)
    return decode_jwt_token(token)


def set_jwt_cookie(response, token):
    """Attach the JWT as an HttpOnly cookie compatible with local HTTP and HTTPS deploys."""
    response.set_cookie(
        JWT_COOKIE_NAME,
        token,
        max_age=JWT_EXPIRES_HOURS * 3600,
        httponly=True,
        samesite="Lax",
        secure=request.is_secure,
        path="/",
    )
    return response


def clear_jwt_cookie(response):
    """Remove the JWT authentication cookie."""
    response.delete_cookie(JWT_COOKIE_NAME, path="/")
    return response


def jwt_required(allowed_roles=None):
    """Protect a Flask view or API route with JWT verification and optional role checks."""
    def decorator(view_func):
        @wraps(view_func)
        def wrapped(*args, **kwargs):
            user = get_current_user(request)
            is_api = request.path.startswith("/api/") or request.is_json
            if not user:
                if is_api:
                    return jsonify({"success": False, "error": "Authentication required. Valid JWT missing or expired."}), 401
                return redirect(url_for("login", next=request.path))

            if allowed_roles and user.get("role") not in allowed_roles:
                if is_api:
                    return jsonify({"success": False, "error": "Insufficient role permissions for this resource."}), 403
                return redirect(url_for("dashboard"))

            return view_func(*args, **kwargs)
        return wrapped
    return decorator

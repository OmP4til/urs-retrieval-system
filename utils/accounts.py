"""
Who may use the app: accounts, passwords and signed-in sessions.

Anyone with an address at the company's domain (``LOGIN_EMAIL_DOMAIN``, glatt.com) can register with
their name and a password. The address is checked for its ending only: no mail is sent, so nothing
proves that the person owns it. ``manage_users.py`` lists the accounts, switches one off, and gives
a new password to someone who has forgotten theirs.

The name goes beside everything a person saves, so no two accounts may share one.

Signing in opens a session: a random token the browser keeps in a cookie. The database holds only
the token's hash, so reading the table does not let anyone in. A session ends after ``SESSION_DAYS``,
on signing out, or at once when the password is changed or the account is switched off.

Both tables live in the job database. Created by ``scripts/migrate_jobs_schema.py``. No model is
involved, so the API can use this.
"""

import hashlib
import re
import secrets
import threading
import unicodedata
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from utils.database import Database, jobs_db
from utils.passwords import hash_password, pretend_to_verify, verify_password
from utils.throttle import Throttle

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS app_users (
    id             bigserial PRIMARY KEY,
    email          text NOT NULL UNIQUE,
    name           text NOT NULL,
    name_key       text NOT NULL UNIQUE,
    password_hash  text NOT NULL,
    disabled       boolean NOT NULL DEFAULT false,
    created_at     timestamptz NOT NULL DEFAULT now(),
    last_login_at  timestamptz
);

CREATE TABLE IF NOT EXISTS app_sessions (
    token_hash  text PRIMARY KEY,
    user_id     bigint NOT NULL REFERENCES app_users (id) ON DELETE CASCADE,
    created_at  timestamptz NOT NULL DEFAULT now(),
    expires_at  timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS app_sessions_user ON app_sessions (user_id);
"""

MIN_PASSWORD_CHARS = 10
MAX_PASSWORD_CHARS = 200
MAX_NAME_CHARS = 100
MAX_EMAIL_CHARS = 254

# Wrong passwords for one address from one computer, and tries of any kind from one computer.
GUESS_LIMIT, COMPUTER_LIMIT, LIMIT_WINDOW_SECONDS = 10, 60, 15 * 60


class AccountError(Exception):
    """It cannot be done. The message is written for the user; ``status`` is the HTTP status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status


@dataclass(frozen=True)
class User:
    id: int
    email: str
    name: str


@dataclass(frozen=True)
class Account:
    """A user with what only this module and ``manage_users.py`` need to know."""
    user: User
    password_hash: str
    disabled: bool = False
    created_at: Optional[datetime] = None
    last_login_at: Optional[datetime] = None


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #
def clean_email(email: str) -> str:
    return email.strip().lower()


def check_email(email: str, domain: str) -> str:
    """The address in lower case. Raises unless it is a plain address at the company's domain."""
    cleaned = clean_email(email)
    if len(cleaned) > MAX_EMAIL_CHARS or not re.fullmatch(
            r"[a-z0-9](?:[a-z0-9._'-]*[a-z0-9])?@" + re.escape(domain), cleaned):
        raise AccountError(f"Use your work email address, ending in @{domain}.")
    return cleaned


def clean_name(name: str) -> str:
    """A display name without invisible characters or repeated spaces."""
    plain = unicodedata.normalize("NFKC", name)
    spaced = "".join(" " if ch.isspace() else ch for ch in plain
                     if ch.isspace() or not unicodedata.category(ch).startswith("C"))
    return " ".join(spaced.split())


def name_key(name: str) -> str:
    """What makes two names the same one: everything but capitals and spacing."""
    return clean_name(name).casefold()


def check_name(name: str) -> str:
    cleaned = clean_name(name)
    if not any(ch.isalpha() for ch in cleaned):
        raise AccountError("Enter your name.")
    if len(cleaned) > MAX_NAME_CHARS:
        raise AccountError(f"The name is longer than {MAX_NAME_CHARS} characters.")
    return cleaned


def check_new_password(password: str, email: str) -> None:
    if len(password) < MIN_PASSWORD_CHARS:
        raise AccountError(f"The password needs at least {MIN_PASSWORD_CHARS} characters.")
    if len(password) > MAX_PASSWORD_CHARS:
        raise AccountError(f"The password is longer than {MAX_PASSWORD_CHARS} characters.")
    if len(set(password)) < 4 or password.lower() in (email, email.split("@")[0]):
        raise AccountError("That password is too easy to guess. Choose another.")


def _token_hash(token: str) -> str:
    # The token is 256 random bits, so unlike a password it needs no slow hash.
    return hashlib.sha256(token.encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
_COLUMNS = "u.id, u.email, u.name, u.password_hash, u.disabled, u.created_at, u.last_login_at"


def _as_account(row: Tuple[Any, ...]) -> Account:
    return Account(User(row[0], row[1], row[2]), *row[3:7])


class AccountStore:
    """PostgreSQL-backed, through the shared connection pool."""

    def __init__(self, database: Database = jobs_db):
        self._run = database.run

    def apply_schema(self) -> None:
        self._run(lambda conn: conn.execute(SCHEMA_SQL))

    def add(self, email: str, name: str, password_hash: str) -> Optional[User]:
        """The new user, or None if the address or the name is taken."""
        row = self._run(lambda conn: conn.execute(
            "INSERT INTO app_users (email, name, name_key, password_hash) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT DO NOTHING RETURNING id", (email, name, name_key(name), password_hash)
        ).fetchone())
        return User(row[0], email, name) if row else None

    def find(self, email: str) -> Optional[Account]:
        row = self._run(lambda conn: conn.execute(
            f"SELECT {_COLUMNS} FROM app_users u WHERE u.email = %s", (email,)).fetchone())
        return _as_account(row) if row else None

    def all(self) -> List[Account]:
        rows = self._run(lambda conn: conn.execute(
            f"SELECT {_COLUMNS} FROM app_users u ORDER BY u.email").fetchall())
        return [_as_account(row) for row in rows]

    def set_password(self, user_id: int, password_hash: str, keep_session: Optional[str]) -> None:
        """Change the password and end the person's other sessions."""
        def work(conn):
            conn.execute("UPDATE app_users SET password_hash = %s WHERE id = %s",
                         (password_hash, user_id))
            conn.execute("DELETE FROM app_sessions WHERE user_id = %s AND token_hash <> %s",
                         (user_id, keep_session or ""))
        self._run(work)

    def set_disabled(self, user_id: int, disabled: bool) -> None:
        def work(conn):
            conn.execute("UPDATE app_users SET disabled = %s WHERE id = %s", (disabled, user_id))
            if disabled:
                conn.execute("DELETE FROM app_sessions WHERE user_id = %s", (user_id,))
        self._run(work)

    def add_session(self, user_id: int, token_hash: str, expires_at: datetime) -> None:
        def work(conn):
            conn.execute("DELETE FROM app_sessions WHERE expires_at <= now()")
            conn.execute("INSERT INTO app_sessions (token_hash, user_id, expires_at) "
                         "VALUES (%s, %s, %s)", (token_hash, user_id, expires_at))
            conn.execute("UPDATE app_users SET last_login_at = now() WHERE id = %s", (user_id,))
        self._run(work)

    def session_user(self, token_hash: str) -> Optional[User]:
        row = self._run(lambda conn: conn.execute(
            "SELECT u.id, u.email, u.name FROM app_sessions s JOIN app_users u ON u.id = s.user_id "
            "WHERE s.token_hash = %s AND s.expires_at > now() AND NOT u.disabled",
            (token_hash,)).fetchone())
        return User(*row) if row else None

    def remove_session(self, token_hash: str) -> None:
        self._run(lambda conn: conn.execute(
            "DELETE FROM app_sessions WHERE token_hash = %s", (token_hash,)))


class InMemoryAccountStore:
    """The same, in dictionaries (tests)."""

    def __init__(self):
        self._accounts: Dict[int, Account] = {}
        self._sessions: Dict[str, Tuple[int, datetime]] = {}
        self._lock = threading.Lock()

    def apply_schema(self) -> None:
        pass

    def add(self, email, name, password_hash):
        with self._lock:
            if any(a.user.email == email or name_key(a.user.name) == name_key(name)
                   for a in self._accounts.values()):
                return None
            user = User(len(self._accounts) + 1, email, name)
            self._accounts[user.id] = Account(user, password_hash)
            return user

    def find(self, email):
        return next((a for a in self._accounts.values() if a.user.email == email), None)

    def all(self):
        return sorted(self._accounts.values(), key=lambda a: a.user.email)

    def _end_sessions(self, user_id, keep=None):
        self._sessions = {token: session for token, session in self._sessions.items()
                          if session[0] != user_id or token == keep}

    def set_password(self, user_id, password_hash, keep_session):
        self._accounts[user_id] = replace(self._accounts[user_id], password_hash=password_hash)
        self._end_sessions(user_id, keep_session)

    def set_disabled(self, user_id, disabled):
        self._accounts[user_id] = replace(self._accounts[user_id], disabled=disabled)
        if disabled:
            self._end_sessions(user_id)

    def add_session(self, user_id, token_hash, expires_at):
        self._sessions[token_hash] = (user_id, expires_at)

    def session_user(self, token_hash):
        user_id, expires_at = self._sessions.get(token_hash, (None, None))
        if user_id is None or expires_at <= datetime.now(timezone.utc):
            return None
        account = self._accounts[user_id]
        return None if account.disabled else account.user

    def remove_session(self, token_hash):
        self._sessions.pop(token_hash, None)


# --------------------------------------------------------------------------- #
# What the API and manage_users.py call
# --------------------------------------------------------------------------- #
class Accounts:
    def __init__(self, store=None, domain: Optional[str] = None, session_days: Optional[float] = None):
        import config
        self.store = store if store is not None else AccountStore()
        self.domain = (domain or config.LOGIN_EMAIL_DOMAIN).strip().lower().lstrip("@")
        self.session_lifetime = timedelta(days=session_days or config.SESSION_DAYS)
        self._guesses = Throttle(GUESS_LIMIT, LIMIT_WINDOW_SECONDS)
        self._computers = Throttle(COMPUTER_LIMIT, LIMIT_WINDOW_SECONDS)

    @staticmethod
    def _allow(throttle: Throttle, key: Any) -> None:
        wait = throttle.attempt(key)
        if wait > 0:
            minutes = max(1, round(wait / 60))
            raise AccountError("Too many attempts. Try again in "
                               f"{minutes} minute{'' if minutes == 1 else 's'}.", 429)

    def register(self, email: str, name: str, password: str, computer: str = "") -> User:
        address = check_email(email, self.domain)
        shown = check_name(name)
        check_new_password(password, address)
        self._allow(self._computers, computer)
        user = self.store.add(address, shown, hash_password(password))
        if user is None:
            if self.store.find(address):
                raise AccountError("There is already an account for that address. Sign in instead.", 409)
            raise AccountError("Someone else already uses that name. Add an initial or your "
                               "department so people can tell you apart.", 409)
        return user

    def check_password(self, email: str, password: str, computer: str = "") -> User:
        """The user, if the password is theirs. Says the same thing whichever part is wrong."""
        address = clean_email(email)
        self._allow(self._computers, computer)
        self._allow(self._guesses, (address, computer))
        account = self.store.find(address)
        if account is None:
            pretend_to_verify(password)
        if account is None or not verify_password(password, account.password_hash):
            raise AccountError("The email address or the password is wrong.", 401)
        if account.disabled:
            raise AccountError("This account has been switched off.", 403)
        self._guesses.clear((address, computer))
        return account.user

    def open_session(self, user: User) -> str:
        """Start a session. Returns the token for the browser, which is not kept anywhere here."""
        token = secrets.token_urlsafe(32)
        self.store.add_session(user.id, _token_hash(token),
                               datetime.now(timezone.utc) + self.session_lifetime)
        return token

    def user_for(self, token: Optional[str]) -> Optional[User]:
        return self.store.session_user(_token_hash(token)) if token else None

    def close_session(self, token: Optional[str]) -> None:
        if token:
            self.store.remove_session(_token_hash(token))

    def change_password(self, user: User, current: str, new: str, token: str,
                        computer: str = "") -> None:
        """Change it, and sign the person out everywhere but here."""
        try:
            self.check_password(user.email, current, computer)
        except AccountError as exc:
            if exc.status != 401:
                raise
            raise AccountError("Your current password is not right.") from exc
        check_new_password(new, user.email)
        self.store.set_password(user.id, hash_password(new), _token_hash(token))

    # -- for manage_users.py ------------------------------------------------- #
    def _existing(self, email: str) -> User:
        account = self.store.find(clean_email(email))
        if account is None:
            raise AccountError(f"There is no account for {clean_email(email)}.", 404)
        return account.user

    def reset_password(self, email: str) -> str:
        """Give the person a new random password and sign them out everywhere. Returns it, once."""
        user = self._existing(email)
        password = secrets.token_urlsafe(12)
        self.store.set_password(user.id, hash_password(password), None)
        return password

    def set_disabled(self, email: str, disabled: bool) -> None:
        self.store.set_disabled(self._existing(email).id, disabled)

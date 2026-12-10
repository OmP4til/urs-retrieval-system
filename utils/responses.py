"""
Reviewer responses: what a person writes against a requirement.

One response per stored requirement, kept in the job queue database (never the
shared requirements database). It is keyed by the requirement's row id, not by a match
run, so a response written today still shows on the same requirement in every later
match of that document.

Concurrent editing
------------------
Several reviewers can work on one document at once, so a save must never silently
overwrite another person's. Every response has a ``version``:

* no response yet                      -> version 0 (nothing saved)
* saving with ``based_on_version = N`` -> succeeds only if the stored version is still N,
                                          and becomes N + 1
* otherwise                            -> not saved; the current response is returned so
                                          the caller can show it and let the user decide

The check and the write are one SQL statement, so two saves racing for the same version
cannot both win.

History
-------
Every successful save also appends a row to ``requirement_response_history``, in the same
transaction, so a version exists in the history exactly when it was saved. The table is
append-only: nothing ever edits or deletes a row, so an overwritten answer can always be
read back. A refused save writes nothing.

"Restoring" an old version is not a special operation: the caller saves its text as a
new version on top of the current one. The usual version rule applies, the history stays
a faithful record, and a restore can itself be undone.

Every successful save is announced with ``pg_notify`` on ``response_saved`` in the same
transaction as the write, so listeners hear about committed changes only. The payload is
ids and a version, not the text: a notification is limited to 8 kB and a response can be
longer than that.
"""

import json
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS requirement_responses (
    requirement_id  bigint PRIMARY KEY,
    document_id     bigint NOT NULL,
    text            text NOT NULL,
    author          text,
    version         integer NOT NULL DEFAULT 1,
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS requirement_responses_document
    ON requirement_responses (document_id);

CREATE TABLE IF NOT EXISTS requirement_response_history (
    requirement_id  bigint NOT NULL,
    version         integer NOT NULL,
    document_id     bigint NOT NULL,
    text            text NOT NULL,
    author          text,
    saved_at        timestamptz NOT NULL,
    PRIMARY KEY (requirement_id, version)
);
"""

# Responses saved before history existed have only their current version on record. Add
# that one, once: it is the most the past can give. Safe to run again.
BACKFILL_HISTORY_SQL = """
INSERT INTO requirement_response_history
    (requirement_id, version, document_id, text, author, saved_at)
SELECT r.requirement_id, r.version, r.document_id, r.text, r.author, r.updated_at
FROM requirement_responses r
WHERE NOT EXISTS (
    SELECT 1 FROM requirement_response_history h
    WHERE h.requirement_id = r.requirement_id AND h.version = r.version)
"""

NOTIFY_CHANNEL = "response_saved"

# Limits shared by the API's validation and the tests.
MAX_TEXT_CHARS = 20_000
MAX_AUTHOR_CHARS = 100
DEFAULT_HISTORY_LIMIT = 50
MAX_HISTORY_LIMIT = 200

_COLUMNS = "requirement_id, document_id, text, author, version, updated_at"

Response = Dict[str, Any]
Version = Dict[str, Any]                  # one entry in a response's history
SaveOutcome = Tuple[bool, Response]       # (saved, the response now stored)


def _as_response(row: tuple) -> Response:
    return {
        'requirement_id': row[0],
        'document_id': row[1],
        'text': row[2],
        'author': row[3],
        'version': row[4],
        'updated_at': row[5].isoformat() if hasattr(row[5], 'isoformat') else row[5],
    }


def _as_version(row: tuple) -> Version:
    return {
        'requirement_id': row[0],
        'version': row[1],
        'text': row[2],
        'author': row[3],
        'saved_at': row[4].isoformat() if hasattr(row[4], 'isoformat') else row[4],
    }


class ResponseStore:
    """PostgreSQL-backed. One connection per thread, reopened if it drops."""

    def __init__(self, conninfo: Optional[str] = None):
        self._conninfo = conninfo
        self._local = threading.local()

    def _conn(self):
        import psycopg
        conn = getattr(self._local, 'conn', None)
        if conn is None or conn.closed:
            conninfo = self._conninfo
            if conninfo is None:
                from utils.db_config import jobs_conninfo
                conninfo = jobs_conninfo()
            conn = psycopg.connect(conninfo)
            self._local.conn = conn
        return conn

    def _run(self, work: Callable[[Any], Any]) -> Any:
        """Run ``work(connection)`` in a transaction; reopen a dropped connection once."""
        import psycopg
        for attempt in (1, 2):
            try:
                conn = self._conn()
                with conn.transaction():
                    return work(conn)
            except psycopg.OperationalError:
                self._local.conn = None
                if attempt == 2:
                    raise
        return None   # unreachable; keeps the type checker content

    # ------------------------------------------------------------------ #
    def apply_schema(self) -> None:
        def work(conn):
            conn.execute(SCHEMA_SQL)
            conn.execute(BACKFILL_HISTORY_SQL)
        self._run(work)

    def history(self, requirement_id: int, limit: int = DEFAULT_HISTORY_LIMIT) -> List[Version]:
        """The saved versions of one response, newest first."""
        rows = self._run(lambda conn: conn.execute(
            "SELECT requirement_id, version, text, author, saved_at "
            "FROM requirement_response_history WHERE requirement_id = %s "
            "ORDER BY version DESC LIMIT %s", (requirement_id, limit)).fetchall())
        return [_as_version(row) for row in rows]

    def list_for_document(self, document_id: int) -> List[Response]:
        rows = self._run(lambda conn: conn.execute(
            f"SELECT {_COLUMNS} FROM requirement_responses WHERE document_id = %s "
            "ORDER BY requirement_id", (document_id,)).fetchall())
        return [_as_response(row) for row in rows]

    def get(self, requirement_id: int) -> Optional[Response]:
        row = self._run(lambda conn: conn.execute(
            f"SELECT {_COLUMNS} FROM requirement_responses WHERE requirement_id = %s",
            (requirement_id,)).fetchone())
        return _as_response(row) if row else None

    def save(self, document_id: int, requirement_id: int, text: str,
             author: Optional[str], based_on_version: int) -> SaveOutcome:
        """
        Save ``text`` if ``based_on_version`` is still the stored version.

        Returns ``(True, saved response)``, or ``(False, current response)`` when someone
        else got there first. ``based_on_version`` is 0 when the caller has seen no response.
        """
        def work(conn) -> SaveOutcome:
            if based_on_version == 0:
                row = conn.execute(
                    "INSERT INTO requirement_responses "
                    "(requirement_id, document_id, text, author, version, updated_at) "
                    "VALUES (%s, %s, %s, %s, 1, now()) "
                    f"ON CONFLICT (requirement_id) DO NOTHING RETURNING {_COLUMNS}",
                    (requirement_id, document_id, text, author)).fetchone()
            else:
                row = conn.execute(
                    "UPDATE requirement_responses "
                    "SET text = %s, author = %s, version = version + 1, updated_at = now() "
                    "WHERE requirement_id = %s AND version = %s "
                    f"RETURNING {_COLUMNS}",
                    (text, author, requirement_id, based_on_version)).fetchone()

            if row is None:
                current = conn.execute(
                    f"SELECT {_COLUMNS} FROM requirement_responses WHERE requirement_id = %s",
                    (requirement_id,)).fetchone()
                if current is None:
                    # Asked to update a response that does not exist: report "nothing saved yet".
                    return False, {'requirement_id': requirement_id, 'document_id': document_id,
                                   'text': '', 'author': None, 'version': 0, 'updated_at': None}
                return False, _as_response(current)

            saved = _as_response(row)
            # The version exists in the history exactly when it was saved: same transaction.
            conn.execute(
                "INSERT INTO requirement_response_history "
                "(requirement_id, version, document_id, text, author, saved_at) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (row[0], row[4], row[1], row[2], row[3], row[5]))
            # Delivered when this transaction commits, never for a rolled-back save.
            conn.execute("SELECT pg_notify(%s, %s)", (NOTIFY_CHANNEL, json.dumps({
                'document_id': document_id, 'requirement_id': requirement_id,
                'version': saved['version']})))
            return True, saved

        return self._run(work)


class InMemoryResponseStore:
    """
    The same interface with no database, for tests.

    PostgreSQL announces saves through NOTIFY; this double announces them itself, to
    whatever was registered with ``add_listener`` (the API registers its live hub).
    """

    def __init__(self):
        self._rows: Dict[int, Response] = {}
        self._history: Dict[int, List[Version]] = {}
        self._listeners: List[Callable[[Response], None]] = []
        self._lock = threading.Lock()

    def add_listener(self, listener: Callable[[Response], None]) -> None:
        self._listeners.append(listener)

    def apply_schema(self) -> None:
        return None

    def history(self, requirement_id: int, limit: int = DEFAULT_HISTORY_LIMIT) -> List[Version]:
        with self._lock:
            return [dict(v) for v in reversed(self._history.get(requirement_id, []))][:limit]

    def list_for_document(self, document_id: int) -> List[Response]:
        with self._lock:
            return [dict(r) for r in sorted(self._rows.values(), key=lambda r: r['requirement_id'])
                    if r['document_id'] == document_id]

    def get(self, requirement_id: int) -> Optional[Response]:
        with self._lock:
            row = self._rows.get(requirement_id)
            return dict(row) if row else None

    def save(self, document_id: int, requirement_id: int, text: str,
             author: Optional[str], based_on_version: int) -> SaveOutcome:
        import datetime
        with self._lock:
            current = self._rows.get(requirement_id)
            stored_version = current['version'] if current else 0
            if stored_version != based_on_version:
                return False, dict(current) if current else {
                    'requirement_id': requirement_id, 'document_id': document_id,
                    'text': '', 'author': None, 'version': 0, 'updated_at': None}
            saved = {'requirement_id': requirement_id, 'document_id': document_id, 'text': text,
                     'author': author, 'version': stored_version + 1,
                     'updated_at': datetime.datetime.now(datetime.timezone.utc).isoformat()}
            self._rows[requirement_id] = saved
            self._history.setdefault(requirement_id, []).append({
                'requirement_id': requirement_id, 'version': saved['version'], 'text': text,
                'author': author, 'saved_at': saved['updated_at']})
            result = dict(saved)
        for listener in self._listeners:
            listener(dict(result))
        return True, result

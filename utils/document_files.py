"""
Which stored file is the original Word document of a stored document.

The responses a reviewer writes are put back into the customer's own file (see
``utils/docx_responses.py``), so the file is kept: a ``.docx`` as uploaded, a legacy ``.doc`` as
the ``.docx`` it was converted to. Only the path is kept here, relative to the uploads directory;
the file itself sits in its own folder there. A document is found by its name, as in
``document_profiles``. Created by ``scripts/migrate_jobs_schema.py``. No model is involved, so the
API can use it.
"""

from typing import Dict, Optional

from utils.database import Database, jobs_db

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS document_files (
    document_name text PRIMARY KEY,
    path          text NOT NULL,
    stored_at     timestamptz NOT NULL DEFAULT now()
);
"""


class DocumentFileStore:
    """PostgreSQL-backed, through the shared connection pool."""

    def __init__(self, database: Database = jobs_db):
        self._run = database.run

    def apply_schema(self) -> None:
        self._run(lambda conn: conn.execute(SCHEMA_SQL))

    def save(self, document_name: str, path: str) -> Optional[str]:
        """Remember the file for this document. Returns the path it replaced, if any."""
        def work(conn):
            row = conn.execute("SELECT path FROM document_files WHERE document_name = %s "
                               "FOR UPDATE", (document_name,)).fetchone()
            conn.execute(
                "INSERT INTO document_files (document_name, path) VALUES (%s, %s) "
                "ON CONFLICT (document_name) DO UPDATE SET path = EXCLUDED.path, stored_at = now()",
                (document_name, path))
            return row[0] if row else None

        return self._run(work)

    def get(self, document_name: str) -> Optional[str]:
        def work(conn):
            row = conn.execute("SELECT path FROM document_files WHERE document_name = %s",
                               (document_name,)).fetchone()
            return row[0] if row else None

        return self._run(work)


class InMemoryDocumentFileStore:
    """The same, in a dictionary (tests)."""

    def __init__(self):
        self._rows: Dict[str, str] = {}

    def apply_schema(self) -> None:
        pass

    def save(self, document_name: str, path: str) -> Optional[str]:
        previous = self._rows.get(document_name)
        self._rows[document_name] = path
        return previous

    def get(self, document_name: str) -> Optional[str]:
        return self._rows.get(document_name)

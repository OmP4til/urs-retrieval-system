"""
Who a URS is from and what kind of machine it asks for.

Glatt may offer one customer something it would not offer another, so a new URS is matched
against the same customer's earlier documents first, then against documents for the same kind
of machine, and only then against everything else (see ``utils/matching_service.py``).

A profile is filed under the document's name, the one thing that survives a document being
deleted and read again. It lives in the job database (``urs_jobs``); the shared requirements
database is not touched. Created by ``scripts/migrate_jobs_schema.py``. No model is involved,
so the API can use it.
"""

import threading
from typing import Any, Callable, Dict, Iterable, List, Optional

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS document_profiles (
    document_name text PRIMARY KEY,
    customer      text,
    machine_types text[] NOT NULL DEFAULT '{}',
    updated_at    timestamptz NOT NULL DEFAULT now()
);
"""

MAX_CUSTOMER_CHARS = 120

Profile = Dict[str, Any]        # {'customer': str | None, 'machine_types': [str]}


def clean_customer(name: Optional[str]) -> Optional[str]:
    """A customer name with control characters and repeated spaces removed, or None if empty."""
    if name is None:
        return None
    spaced = "".join(" " if ch < " " or ch == "\x7f" else ch for ch in name)
    return " ".join(spaced.split())[:MAX_CUSTOMER_CHARS].strip() or None


def customer_key(name: Optional[str]) -> str:
    """What makes two spellings the same customer: letters and digits, ignoring case."""
    return "".join(ch for ch in (name or "").casefold() if ch.isalnum())


def _spelling(customer: str, others: Iterable[Optional[str]]) -> str:
    """The spelling already on file for this customer, so "zydus" joins "Zydus"."""
    key = customer_key(customer)
    for other in others:
        if other and customer_key(other) == key:
            return other
    return customer


def customer_names(profiles: Dict[str, Profile]) -> List[str]:
    """Every customer on file, one spelling each, in alphabetical order."""
    found: Dict[str, str] = {}
    for profile in profiles.values():
        if profile.get("customer"):
            found.setdefault(customer_key(profile["customer"]), profile["customer"])
    return sorted(found.values(), key=str.casefold)


def preference_for(document_name: str, profiles: Dict[str, Profile]) -> Optional[Dict[str, Any]]:
    """
    What matching should look at first for this document, or None if nothing is known about it.

    ``customer_documents`` are the other documents of the same customer; ``machine_documents``
    are other documents sharing at least one machine type.
    """
    mine = profiles.get(document_name)
    if not mine or not (mine.get("customer") or mine.get("machine_types")):
        return None
    key = customer_key(mine.get("customer"))
    machines = set(mine.get("machine_types") or [])
    others = {name: p for name, p in profiles.items() if name != document_name}
    return {
        "customer": mine.get("customer"),
        "machine_types": sorted(machines),
        "customer_documents": sorted(
            name for name, p in others.items() if key and customer_key(p.get("customer")) == key),
        "machine_documents": sorted(
            name for name, p in others.items() if machines & set(p.get("machine_types") or [])),
        # So a match can be labelled with whose document it came from.
        "customers_by_document": {
            name: p["customer"] for name, p in others.items() if p.get("customer")},
    }


class DocumentProfileStore:
    """PostgreSQL-backed. One connection per thread, reopened if it drops."""

    def __init__(self, conninfo: Optional[str] = None):
        self._conninfo = conninfo
        self._local = threading.local()

    def _run(self, work: Callable[[Any], Any]) -> Any:
        import psycopg
        for attempt in (1, 2):
            try:
                conn = getattr(self._local, "conn", None)
                if conn is None or conn.closed:
                    conninfo = self._conninfo
                    if conninfo is None:
                        from utils.db_config import jobs_conninfo
                        conninfo = jobs_conninfo()
                    conn = self._local.conn = psycopg.connect(conninfo)
                with conn.transaction():
                    return work(conn)
            except psycopg.OperationalError:
                self._local.conn = None
                if attempt == 2:
                    raise
        return None

    def apply_schema(self) -> None:
        self._run(lambda conn: conn.execute(SCHEMA_SQL))

    def save(self, document_name: str, customer: Optional[str] = None,
             machine_types: Optional[List[str]] = None) -> Profile:
        """
        File or change a document's profile. ``None`` leaves that part as it was, so reading a
        stored document again without saying who it is from does not forget it.
        """
        name = clean_customer(customer)

        def work(conn):
            chosen = name
            if chosen:
                on_file = [row[0] for row in conn.execute(
                    "SELECT DISTINCT customer FROM document_profiles "
                    "WHERE customer IS NOT NULL AND document_name <> %s ORDER BY customer",
                    (document_name,)).fetchall()]
                chosen = _spelling(chosen, on_file)
            row = conn.execute(
                """
                INSERT INTO document_profiles AS p (document_name, customer, machine_types)
                VALUES (%(doc)s, %(customer)s, COALESCE(%(machines)s::text[], '{}'))
                ON CONFLICT (document_name) DO UPDATE SET
                    customer = COALESCE(%(customer)s, p.customer),
                    machine_types = COALESCE(%(machines)s::text[], p.machine_types),
                    updated_at = now()
                RETURNING customer, machine_types
                """,
                {"doc": document_name, "customer": chosen, "machines": machine_types},
            ).fetchone()
            return {"customer": row[0], "machine_types": list(row[1])}

        return self._run(work)

    def all(self) -> Dict[str, Profile]:
        def work(conn):
            found = conn.execute(
                "SELECT document_name, customer, machine_types FROM document_profiles").fetchall()
            return {doc: {"customer": customer, "machine_types": list(machines)}
                    for doc, customer, machines in found}

        return self._run(work)


class InMemoryDocumentProfileStore:
    """The same, in a dictionary (tests)."""

    def __init__(self):
        self._rows: Dict[str, Profile] = {}

    def apply_schema(self) -> None:
        pass

    def save(self, document_name: str, customer: Optional[str] = None,
             machine_types: Optional[List[str]] = None) -> Profile:
        row = self._rows.setdefault(document_name, {"customer": None, "machine_types": []})
        name = clean_customer(customer)
        if name:
            row["customer"] = _spelling(
                name, (p["customer"] for doc, p in self._rows.items() if doc != document_name))
        if machine_types is not None:
            row["machine_types"] = list(machine_types)
        return {"customer": row["customer"], "machine_types": list(row["machine_types"])}

    def all(self) -> Dict[str, Profile]:
        return {doc: {"customer": p["customer"], "machine_types": list(p["machine_types"])}
                for doc, p in self._rows.items()}

"""
What every Claude request cost.

One row per request, in the job database (``urs_jobs``). Rows are only ever added, so a month's
spend can always be recounted. ``utils/claude_client.py`` writes them and reads the month's total
before it sends the next request. Created by ``scripts/migrate_jobs_schema.py``. No model is
involved, so the API can use it.
"""

import threading
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS claude_usage (
    id                 bigserial PRIMARY KEY,
    created_at         timestamptz NOT NULL DEFAULT now(),
    purpose            text NOT NULL,
    document_name      text,
    model              text NOT NULL,
    input_tokens       integer NOT NULL DEFAULT 0,
    output_tokens      integer NOT NULL DEFAULT 0,
    cache_read_tokens  integer NOT NULL DEFAULT 0,
    cache_write_tokens integer NOT NULL DEFAULT 0,
    cost_usd           numeric(12, 6) NOT NULL
);
CREATE INDEX IF NOT EXISTS claude_usage_created_at ON claude_usage (created_at);
"""

FIELDS = ("purpose", "document_name", "model", "input_tokens", "output_tokens",
          "cache_read_tokens", "cache_write_tokens", "cost_usd")


def month_start(now: Optional[datetime] = None) -> datetime:
    """Midnight UTC on the first of this calendar month."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


class ClaudeUsageStore:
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

    def record(self, entry: Dict[str, Any]) -> None:
        columns = ", ".join(FIELDS)
        values = ", ".join(f"%({field})s" for field in FIELDS)
        self._run(lambda conn: conn.execute(
            f"INSERT INTO claude_usage ({columns}) VALUES ({values})",
            {field: entry.get(field) for field in FIELDS}))

    def spent_since(self, start: datetime) -> float:
        return self._run(lambda conn: float(conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) FROM claude_usage WHERE created_at >= %s",
            (start,)).fetchone()[0]))

    def by_purpose_since(self, start: datetime) -> List[Dict[str, Any]]:
        def work(conn):
            rows = conn.execute(
                "SELECT purpose, COUNT(*), SUM(cost_usd) FROM claude_usage "
                "WHERE created_at >= %s GROUP BY purpose ORDER BY SUM(cost_usd) DESC",
                (start,)).fetchall()
            return [{"purpose": p, "requests": n, "cost_usd": float(cost)} for p, n, cost in rows]

        return self._run(work)


class InMemoryClaudeUsageStore:
    """The same, in a list (tests)."""

    def __init__(self):
        self.rows: List[Dict[str, Any]] = []

    def apply_schema(self) -> None:
        pass

    def record(self, entry: Dict[str, Any]) -> None:
        row = {field: entry.get(field) for field in FIELDS}
        row["created_at"] = datetime.now(timezone.utc)
        self.rows.append(row)

    def spent_since(self, start: datetime) -> float:
        return sum(r["cost_usd"] for r in self.rows if r["created_at"] >= start)

    def by_purpose_since(self, start: datetime) -> List[Dict[str, Any]]:
        totals: Dict[str, Dict[str, Any]] = {}
        for row in self.rows:
            if row["created_at"] >= start:
                total = totals.setdefault(
                    row["purpose"], {"purpose": row["purpose"], "requests": 0, "cost_usd": 0.0})
                total["requests"] += 1
                total["cost_usd"] += row["cost_usd"]
        return sorted(totals.values(), key=lambda t: -t["cost_usd"])

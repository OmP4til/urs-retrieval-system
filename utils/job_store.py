"""
Progress and results for background jobs.

procrastinate tracks whether a job is queued, running, succeeded or failed, but
not how far along it is or what it produced. Workers record both here, in the
job queue database:

    job_progress  one row per job: stage, done, total, error
    job_results   one row per job: the JSON result

Progress is also sent with ``pg_notify`` on the ``job_progress`` channel, so a
future listener can push it to browsers without polling.
"""

import json
import threading
import time
from typing import Any, Dict, Optional

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS job_progress (
    job_id      bigint PRIMARY KEY,
    stage       text,
    done        integer NOT NULL DEFAULT 0,
    total       integer NOT NULL DEFAULT 0,
    error       text,
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS job_results (
    job_id      bigint PRIMARY KEY,
    result      jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
"""

NOTIFY_CHANNEL = "job_progress"

# Matching reports progress once per requirement; writing every one would be
# hundreds of database round trips for no visible gain.
MIN_SECONDS_BETWEEN_WRITES = 0.5


class JobStore:
    """PostgreSQL-backed store. One connection per thread, reopened if it drops."""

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
            conn = psycopg.connect(conninfo, autocommit=True)
            self._local.conn = conn
            self._local.last_write = {}
        return conn

    def _execute(self, sql: str, params: tuple = ()):
        import psycopg
        try:
            return self._conn().execute(sql, params)
        except psycopg.OperationalError:
            self._local.conn = None      # dropped connection: reopen once and retry
            return self._conn().execute(sql, params)

    # ------------------------------------------------------------------ #
    def report_progress(self, job_id: int, stage: str, done: int, total: int) -> None:
        # Throttle per job and stage, but always write the final step.
        self._conn()
        key = (job_id, stage)
        now = time.monotonic()
        if done < total and now - self._local.last_write.get(key, 0.0) < MIN_SECONDS_BETWEEN_WRITES:
            return
        self._local.last_write[key] = now

        self._execute("""
            INSERT INTO job_progress (job_id, stage, done, total, error, updated_at)
            VALUES (%s, %s, %s, %s, NULL, now())
            ON CONFLICT (job_id) DO UPDATE
            SET stage = EXCLUDED.stage, done = EXCLUDED.done, total = EXCLUDED.total,
                error = NULL, updated_at = now()
        """, (job_id, stage, done, total))
        self._execute("SELECT pg_notify(%s, %s)", (NOTIFY_CHANNEL, json.dumps(
            {'job_id': job_id, 'stage': stage, 'done': done, 'total': total})))

    def report_error(self, job_id: int, message: str) -> None:
        self._execute("""
            INSERT INTO job_progress (job_id, stage, done, total, error, updated_at)
            VALUES (%s, 'failed', 0, 0, %s, now())
            ON CONFLICT (job_id) DO UPDATE SET stage = 'failed', error = EXCLUDED.error, updated_at = now()
        """, (job_id, message[:2000]))

    def get_progress(self, job_id: int) -> Optional[Dict[str, Any]]:
        row = self._execute(
            "SELECT stage, done, total, error FROM job_progress WHERE job_id = %s",
            (job_id,)).fetchone()
        if row is None:
            return None
        return {'stage': row[0], 'done': row[1], 'total': row[2], 'error': row[3]}

    def save_result(self, job_id: int, result: Dict[str, Any]) -> None:
        """Store (or replace) a job's result. Replacing is what makes a re-run safe."""
        self._execute("""
            INSERT INTO job_results (job_id, result) VALUES (%s, %s::jsonb)
            ON CONFLICT (job_id) DO UPDATE SET result = EXCLUDED.result, created_at = now()
        """, (job_id, json.dumps(result)))

    def get_result(self, job_id: int) -> Optional[Dict[str, Any]]:
        row = self._execute("SELECT result FROM job_results WHERE job_id = %s", (job_id,)).fetchone()
        return row[0] if row else None

    def get_queued_times(self, job_ids) -> Dict[int, str]:
        """When each job was queued, as ISO timestamps. procrastinate records it in its event log."""
        ids = list(job_ids)
        if not ids:
            return {}
        rows = self._execute(
            "SELECT job_id, min(at) FROM procrastinate_events "
            "WHERE type = 'deferred' AND job_id = ANY(%s) GROUP BY job_id", (ids,)).fetchall()
        return {job_id: at.isoformat() for job_id, at in rows}

    def apply_schema(self) -> None:
        self._execute(SCHEMA_SQL)


class InMemoryJobStore:
    """Same interface, no database. For tests."""

    def __init__(self):
        self.progress: Dict[int, Dict[str, Any]] = {}
        self.results: Dict[int, Dict[str, Any]] = {}

    def report_progress(self, job_id, stage, done, total):
        self.progress[job_id] = {'stage': stage, 'done': done, 'total': total, 'error': None}

    def report_error(self, job_id, message):
        self.progress[job_id] = {'stage': 'failed', 'done': 0, 'total': 0, 'error': message}

    def get_progress(self, job_id):
        return self.progress.get(job_id)

    def save_result(self, job_id, result):
        self.results[job_id] = result

    def get_result(self, job_id):
        return self.results.get(job_id)

    def get_queued_times(self, job_ids):
        return {}

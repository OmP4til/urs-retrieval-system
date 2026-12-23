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
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from utils.database import Database, jobs_db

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
    """PostgreSQL-backed, through the shared connection pool."""

    def __init__(self, database: Database = jobs_db):
        self._database = database
        self._last_write: Dict[Tuple[int, str], float] = {}

    def _write(self, sql: str, params: tuple = ()) -> None:
        self._database.run(lambda conn: conn.execute(sql, params))

    def _rows(self, sql: str, params: tuple = ()) -> List[tuple]:
        return self._database.run(lambda conn: conn.execute(sql, params).fetchall())

    def check_connection(self) -> bool:
        return self._database.answers()

    # ------------------------------------------------------------------ #
    def report_progress(self, job_id: int, stage: str, done: int, total: int) -> None:
        # Throttle per job and stage, but always write the final step.
        key = (job_id, stage)
        now = time.monotonic()
        if done < total and now - self._last_write.get(key, 0.0) < MIN_SECONDS_BETWEEN_WRITES:
            return
        self._last_write = {k: at for k, at in self._last_write.items() if k[0] == job_id}
        self._last_write[key] = now

        payload = json.dumps({'job_id': job_id, 'stage': stage, 'done': done, 'total': total})
        self._write("""
            WITH told AS (SELECT pg_notify(%s, %s))
            INSERT INTO job_progress (job_id, stage, done, total, error, updated_at)
            SELECT %s, %s, %s, %s, NULL, now() FROM told
            ON CONFLICT (job_id) DO UPDATE
            SET stage = EXCLUDED.stage, done = EXCLUDED.done, total = EXCLUDED.total,
                error = NULL, updated_at = now()
        """, (NOTIFY_CHANNEL, payload, job_id, stage, done, total))

    def report_error(self, job_id: int, message: str) -> None:
        self._write("""
            INSERT INTO job_progress (job_id, stage, done, total, error, updated_at)
            VALUES (%s, 'failed', 0, 0, %s, now())
            ON CONFLICT (job_id) DO UPDATE SET stage = 'failed', error = EXCLUDED.error, updated_at = now()
        """, (job_id, message[:2000]))

    def get_progress(self, job_id: int) -> Optional[Dict[str, Any]]:
        return self.get_progress_for([job_id]).get(job_id)

    def get_progress_for(self, job_ids: Iterable[int]) -> Dict[int, Dict[str, Any]]:
        """The progress of several jobs in one query. A job that has reported nothing is left out."""
        ids = list(job_ids)
        if not ids:
            return {}
        rows = self._rows("SELECT job_id, stage, done, total, error FROM job_progress "
                          "WHERE job_id = ANY(%s)", (ids,))
        return {row[0]: {'stage': row[1], 'done': row[2], 'total': row[3], 'error': row[4]}
                for row in rows}

    def save_result(self, job_id: int, result: Dict[str, Any]) -> None:
        """Store (or replace) a job's result. Replacing is what makes a re-run safe."""
        self._write("""
            INSERT INTO job_results (job_id, result) VALUES (%s, %s::jsonb)
            ON CONFLICT (job_id) DO UPDATE SET result = EXCLUDED.result, created_at = now()
        """, (job_id, json.dumps(result)))

    def get_result_json(self, job_id: int) -> Optional[str]:
        """The result as JSON text. A big one is sent on as it is, not decoded and encoded again."""
        rows = self._rows("SELECT result::text FROM job_results WHERE job_id = %s", (job_id,))
        return rows[0][0] if rows else None

    def get_result(self, job_id: int) -> Optional[Dict[str, Any]]:
        rows = self._rows("SELECT result FROM job_results WHERE job_id = %s", (job_id,))
        return rows[0][0] if rows else None

    def get_queued_times(self, job_ids) -> Dict[int, str]:
        """When each job was queued, as ISO timestamps. procrastinate records it in its event log."""
        ids = list(job_ids)
        if not ids:
            return {}
        rows = self._rows(
            "SELECT job_id, min(at) FROM procrastinate_events "
            "WHERE type = 'deferred' AND job_id = ANY(%s) GROUP BY job_id", (ids,))
        return {job_id: at.isoformat() for job_id, at in rows}

    def apply_schema(self) -> None:
        self._write(SCHEMA_SQL)


class InMemoryJobStore:
    """Same interface, no database. For tests."""

    def __init__(self):
        self.progress: Dict[int, Dict[str, Any]] = {}
        self.results: Dict[int, Dict[str, Any]] = {}

    def report_progress(self, job_id, stage, done, total):
        self.progress[job_id] = {'stage': stage, 'done': done, 'total': total, 'error': None}

    def report_error(self, job_id, message):
        self.progress[job_id] = {'stage': 'failed', 'done': 0, 'total': 0, 'error': message}

    def check_connection(self):
        return True

    def get_progress(self, job_id):
        return self.progress.get(job_id)

    def get_result_json(self, job_id):
        result = self.get_result(job_id)
        return None if result is None else json.dumps(result)

    def get_progress_for(self, job_ids):
        return {job_id: self.progress[job_id] for job_id in job_ids if job_id in self.progress}

    def save_result(self, job_id, result):
        self.results[job_id] = result

    def get_result(self, job_id):
        return self.results.get(job_id)

    def get_queued_times(self, job_ids):
        return {}

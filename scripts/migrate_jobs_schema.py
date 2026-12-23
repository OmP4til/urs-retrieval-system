#!/usr/bin/env python3
"""
Create the job queue database and its tables. Safe to run more than once.

    python scripts/migrate_jobs_schema.py

Creates the database named by JOBS_DB (default ``urs_jobs``) if it does not
exist, applies procrastinate's schema if it is not there yet, and creates the
job_progress / job_results / requirement_responses / requirement_response_history /
match_feedback / abbreviations / document_profiles / claude_usage / document_files /
app_users / app_sessions tables. It never touches the requirements database.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg
from psycopg import sql

from utils.abbreviations import SCHEMA_SQL as ABBREVIATIONS_SCHEMA_SQL
from utils.accounts import SCHEMA_SQL as ACCOUNTS_SCHEMA_SQL
from utils.claude_usage import SCHEMA_SQL as CLAUDE_USAGE_SCHEMA_SQL
from utils.document_files import SCHEMA_SQL as FILES_SCHEMA_SQL
from utils.db_config import JOBS_DB_NAME, conninfo, jobs_conninfo
from utils.document_profiles import SCHEMA_SQL as PROFILES_SCHEMA_SQL
from utils.feedback import SCHEMA_SQL as FEEDBACK_SCHEMA_SQL
from utils.job_store import SCHEMA_SQL
from utils.responses import BACKFILL_HISTORY_SQL
from utils.responses import SCHEMA_SQL as RESPONSES_SCHEMA_SQL


def ensure_database() -> None:
    with psycopg.connect(conninfo("postgres"), autocommit=True) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s",
                              (JOBS_DB_NAME,)).fetchone()
        if exists:
            print(f"database {JOBS_DB_NAME}: already exists")
        else:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(JOBS_DB_NAME)))
            print(f"database {JOBS_DB_NAME}: created")


def procrastinate_schema_applied() -> bool:
    with psycopg.connect(jobs_conninfo()) as conn:
        return conn.execute("SELECT to_regclass('public.procrastinate_jobs')").fetchone()[0] is not None


async def apply_procrastinate_schema() -> None:
    from utils import jobs
    async with jobs.app.open_async():
        await jobs.app.schema_manager.apply_schema_async()


def main() -> None:
    ensure_database()

    if procrastinate_schema_applied():
        print("procrastinate schema: already applied")
    else:
        asyncio.run(apply_procrastinate_schema(), loop_factory=asyncio.SelectorEventLoop)
        print("procrastinate schema: applied")

    with psycopg.connect(jobs_conninfo(), autocommit=True) as conn:
        conn.execute(SCHEMA_SQL)
        conn.execute(RESPONSES_SCHEMA_SQL)
        conn.execute(FEEDBACK_SCHEMA_SQL)
        conn.execute(ABBREVIATIONS_SCHEMA_SQL)
        conn.execute(PROFILES_SCHEMA_SQL)
        conn.execute(CLAUDE_USAGE_SCHEMA_SQL)
        conn.execute(FILES_SCHEMA_SQL)
        conn.execute(ACCOUNTS_SCHEMA_SQL)
        conn.execute(BACKFILL_HISTORY_SQL)
    print("job_progress, job_results, requirement_responses (+ history), match_feedback, "
          "abbreviations, document_profiles, claude_usage, document_files, app_users, app_sessions: ready")


if __name__ == "__main__":
    main()

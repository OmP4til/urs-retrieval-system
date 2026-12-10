"""
PostgreSQL connection settings, shared by the app, the API and the workers.

Kept free of heavy imports on purpose: the API process must start without
loading the embedding model, so it cannot import
``utils.postgres_vectorstore_gemini`` (which loads it at import time).
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

# Anchored to the project root, not the working directory.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Job queue state (procrastinate's tables, job progress, job results) lives in
# its own database so the shared requirements database is never altered.
JOBS_DB_NAME = os.getenv("JOBS_DB", "urs_jobs")


def get_db_password() -> str:
    """
    Read the Postgres password from the environment.

    Accepts POSTGRES_PASSWORD or DB_PASSWORD so existing .env files keep
    working. There is deliberately no default - a credential committed to the
    repository is a credential published to anyone who can read it.
    """
    password = os.getenv('POSTGRES_PASSWORD') or os.getenv('DB_PASSWORD')
    if not password:
        raise RuntimeError(
            "Database password not set. Add POSTGRES_PASSWORD (or DB_PASSWORD) "
            "to your .env file - see .env.example. It is intentionally not "
            "hardcoded."
        )
    return password


def connection_params(database: Optional[str] = None) -> Dict[str, Any]:
    """Keyword arguments for ``psycopg2.connect`` / ``psycopg.connect``."""
    return {
        'host': os.getenv('POSTGRES_HOST', 'localhost'),
        'port': int(os.getenv('POSTGRES_PORT', '5433')),
        'database': database or os.getenv('POSTGRES_DB', 'urs_gemini'),
        'user': os.getenv('POSTGRES_USER', 'postgres'),
        'password': get_db_password(),
    }


def conninfo(database: Optional[str] = None) -> str:
    """A libpq connection string for the given database (default: the requirements DB)."""
    from psycopg.conninfo import make_conninfo
    p = connection_params(database)
    return make_conninfo(host=p['host'], port=p['port'], dbname=p['database'],
                         user=p['user'], password=p['password'])


def jobs_conninfo() -> str:
    """Connection string for the job queue database."""
    return conninfo(JOBS_DB_NAME)

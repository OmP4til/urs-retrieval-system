"""
Shared connections to PostgreSQL.

Every store used to keep one connection for each thread that called it. The API answers from up to
40 threads and has several stores, so ten people opening a result at the same moment asked for more
connections than PostgreSQL allows (100), and about half of their requests failed. Each process now
has one small pool for each database, and every store borrows from it for the length of one
transaction. When all connections are busy a request waits a few milliseconds for its turn.

    from utils.database import jobs_db
    rows = jobs_db.run(lambda conn: conn.execute("SELECT ...").fetchall())

Connections are opened on first use, so importing this needs no database.
"""

import atexit
import threading
from typing import Any, Callable, Optional, TypeVar

from utils.db_config import conninfo, jobs_conninfo

T = TypeVar("T")

# How long a request waits for a connection before giving up. Reached only when the database is
# down or far behind.
WAIT_SECONDS = 10.0

# How many dead connections a request may be handed before it stops checking and just tries.
CHECKED_ATTEMPTS = 3


def _is_alive(conn) -> bool:
    """False when the server has dropped this connection. Asked before any work is done on it."""
    from psycopg import OperationalError
    from psycopg_pool import ConnectionPool
    try:
        ConnectionPool.check_connection(conn)
        return True
    except OperationalError:
        return False


class Database:
    """One database, reached through a pool of at most ``DB_POOL_SIZE`` connections."""

    def __init__(self, conninfo_source: Callable[[], str], max_size: Optional[int] = None):
        self._conninfo_source = conninfo_source
        self._max_size = max_size
        self._pool = None
        self._lock = threading.Lock()

    def _get_pool(self):
        with self._lock:
            if self._pool is None:
                from config import DB_POOL_SIZE
                from psycopg_pool import ConnectionPool
                self._pool = ConnectionPool(
                    self._conninfo_source(), min_size=1, max_size=self._max_size or DB_POOL_SIZE,
                    timeout=WAIT_SECONDS, open=True)
                atexit.register(self.close)
            return self._pool

    def run(self, work: Callable[[Any], T], timeout: Optional[float] = None) -> T:
        """
        ``work(connection)`` in one transaction: committed when it returns, undone if it raises.

        ``timeout`` is how long to wait for a connection (default ``WAIT_SECONDS``).
        """
        pool = self._get_pool()
        for _ in range(CHECKED_ATTEMPTS):
            with pool.connection(timeout=timeout) as conn:
                if _is_alive(conn):
                    return work(conn)
            # PostgreSQL restarted, so the others are most likely dead too: replace them all now.
            # The pool's own check waits 1, 2, 4... seconds between dead ones, longer than a request
            # is willing to wait.
            pool.check()
        with pool.connection(timeout=timeout) as conn:
            return work(conn)

    def answers(self, timeout: float = 3.0) -> bool:
        """True when the database can be reached."""
        try:
            self.run(lambda conn: conn.execute("SELECT 1"), timeout=timeout)
            return True
        except Exception:  # noqa: BLE001 - whatever is wrong, it does not answer
            return False

    def close(self) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()


requirements_db = Database(conninfo)
jobs_db = Database(jobs_conninfo)

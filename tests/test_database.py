"""
Tests for utils/database.py - the shared pool, and what happens when PostgreSQL drops connections.

The pool is a fake, so no database is needed.

    python tests/test_database.py
"""

import os
import sys
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from psycopg import OperationalError

from utils.database import Database


class FakeConnection:
    autocommit = True

    def __init__(self, dead=False):
        self.dead = dead

    def execute(self, sql):
        if self.dead:
            raise OperationalError("server closed the connection unexpectedly")
        return sql


class FakePool:
    """Hands out ``connections`` in order; ``check`` throws the dead ones away, as the real one does."""

    def __init__(self, *connections):
        self.connections = list(connections)
        self.checks = 0
        self.timeouts = []

    @contextmanager
    def connection(self, timeout=None):
        self.timeouts.append(timeout)
        yield self.connections.pop(0) if len(self.connections) > 1 else self.connections[0]

    def check(self):
        self.checks += 1
        self.connections = [c for c in self.connections if not c.dead] or [FakeConnection()]


def database(pool):
    db = Database(lambda: "")
    db._pool = pool
    return db


def test_work_runs_once_on_a_live_connection():
    pool, calls = FakePool(FakeConnection()), []
    assert database(pool).run(lambda conn: calls.append(conn) or "answer", timeout=2) == "answer"
    assert len(calls) == 1 and pool.checks == 0 and pool.timeouts == [2]


def test_dead_connections_are_all_replaced_before_any_work_is_done():
    pool, calls = FakePool(*[FakeConnection(dead=True) for _ in range(10)]), []
    assert database(pool).run(lambda conn: calls.append(conn) or "answer") == "answer"
    assert pool.checks == 1                     # once for all ten, not once for each
    assert len(calls) == 1 and not calls[0].dead


def test_an_error_in_the_work_is_raised_and_the_work_is_not_repeated():
    pool, calls = FakePool(FakeConnection()), []

    def work(conn):
        calls.append(conn)
        raise OperationalError("lost half-way")   # it may have been saved, so never try again
    try:
        database(pool).run(work)
        raise AssertionError("the error was hidden")
    except OperationalError as exc:
        assert "half-way" in str(exc)
    assert len(calls) == 1 and pool.checks == 0


def test_a_database_that_stays_down_is_an_error_not_an_endless_loop():
    pool = FakePool(FakeConnection(dead=True))
    pool.check = lambda: None
    assert database(pool).answers() is False
    assert len(pool.timeouts) == 4


def test_nothing_connects_until_the_first_use():
    asked = []
    db = Database(lambda: asked.append(1) or "")
    db.close()
    assert not asked


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

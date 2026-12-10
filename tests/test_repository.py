"""
Tests for utils/repository.py.

A recording fake connection captures the SQL and parameters, so the query
building - paging, the commented-only filter, exact-name matching - is checked
without a database. The queries themselves are exercised against the real
database when the API runs.

    python tests/test_repository.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.repository import RequirementsRepository


class FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=()):
        self.conn.executed.append((" ".join(sql.split()), tuple(params)))

    def fetchall(self):
        return self.conn.rows


class FakeConnection:
    def __init__(self, rows=()):
        self.rows, self.executed, self.closed = list(rows), [], False

    def cursor(self):
        return FakeCursor(self)

    def close(self):
        self.closed = True


def repo_with(rows=()):
    conn = FakeConnection(rows)
    return RequirementsRepository(connect=lambda: conn), conn


def test_list_documents_maps_rows_and_closes_the_connection():
    repo, conn = repo_with([(15, 'B.docx', 4), (3, 'A.docx', 9)])
    assert repo.list_documents() == [
        {'id': 15, 'name': 'B.docx', 'requirement_count': 4},
        {'id': 3, 'name': 'A.docx', 'requirement_count': 9}]
    assert conn.closed


def test_get_document_is_looked_up_by_its_smallest_row_id():
    repo, conn = repo_with([(3, 'A.docx', 9)])
    assert repo.get_document(3) == {'id': 3, 'name': 'A.docx', 'requirement_count': 9}
    sql, params = conn.executed[0]
    assert 'HAVING MIN(id) = %s' in sql and params == (3,)


def test_get_document_returns_none_when_nothing_matches():
    repo, _ = repo_with([])
    assert repo.get_document(404) is None


def test_requirements_match_the_exact_document_name_not_a_pattern():
    repo, conn = repo_with([])
    repo.get_requirements("Spec (final).docx")
    sql, params = conn.executed[0]
    assert 'document_name = %s' in sql and 'LIKE' not in sql.upper()
    assert params == ("Spec (final).docx",)


def test_requirements_paging_and_filter_become_sql():
    repo, conn = repo_with([])
    repo.get_requirements("D.docx", only_commented=True, limit=25, offset=50)
    sql, params = conn.executed[0]
    assert "comments IS NOT NULL AND comments <> ''" in sql
    assert sql.endswith("ORDER BY id LIMIT %s OFFSET %s")
    assert params == ("D.docx", 25, 50)


def test_requirements_without_paging_has_no_limit():
    repo, conn = repo_with([])
    repo.get_requirements("D.docx")
    sql, params = conn.executed[0]
    assert 'LIMIT' not in sql and params == ("D.docx",)


def test_requirement_rows_get_category_and_priority_from_metadata():
    repo, _ = repo_with([
        (1, 'text', None, {'category': 'safety', 'priority': 'high'}, 'precise_pairing'),
        (2, 'bare', '{"x": 1}', None, 'holistic')])
    rows = repo.get_requirements("D.docx")
    assert (rows[0]['category'], rows[0]['priority']) == ('safety', 'high')
    assert (rows[1]['category'], rows[1]['priority']) == ('Unknown', 'Unknown')
    assert rows[1]['comments'] == '{"x": 1}'


def test_check_connection_is_false_when_the_database_is_unreachable():
    def refuse():
        raise ConnectionError("no route")
    assert RequirementsRepository(connect=refuse).check_connection() is False
    repo, _ = repo_with([(1,)])
    assert repo.check_connection() is True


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

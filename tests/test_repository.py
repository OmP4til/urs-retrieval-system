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

from utils.database import Database
from utils.repository import RequirementsRepository


class FakeDatabase:
    """Stands in for utils.database.Database: records what is run and answers with fixed rows."""

    def __init__(self, rows=()):
        self.rows, self.executed = list(rows), []

    def run(self, work, timeout=None):
        return work(self)

    def execute(self, sql, params=()):
        self.executed.append((" ".join(sql.split()), tuple(params)))
        return self

    def fetchall(self):
        return self.rows

    def answers(self):
        return True


def repo_with(rows=()):
    database = FakeDatabase(rows)
    return RequirementsRepository(database), database


def test_list_documents_maps_rows():
    repo, _ = repo_with([(15, 'B.docx', 4), (3, 'A.docx', 9)])
    assert repo.list_documents() == [
        {'id': 15, 'name': 'B.docx', 'requirement_count': 4},
        {'id': 3, 'name': 'A.docx', 'requirement_count': 9}]


def test_get_document_is_looked_up_by_its_smallest_row_id():
    repo, database = repo_with([(3, 'A.docx', 9)])
    assert repo.get_document(3) == {'id': 3, 'name': 'A.docx', 'requirement_count': 9}
    sql, params = database.executed[0]
    assert 'HAVING MIN(id) = %s' in sql and params == (3,)


def test_get_document_returns_none_when_nothing_matches():
    repo, _ = repo_with([])
    assert repo.get_document(404) is None


def test_requirements_match_the_exact_document_name_not_a_pattern():
    repo, database = repo_with([])
    repo.get_requirements("Spec (final).docx")
    sql, params = database.executed[0]
    assert 'document_name = %s' in sql and 'LIKE' not in sql.upper()
    assert params == ("Spec (final).docx",)


def test_requirements_paging_and_filter_become_sql():
    repo, database = repo_with([])
    repo.get_requirements("D.docx", only_commented=True, limit=25, offset=50)
    sql, params = database.executed[0]
    assert "comments IS NOT NULL AND comments <> ''" in sql
    assert sql.endswith("ORDER BY id LIMIT %s OFFSET %s")
    assert params == ("D.docx", 25, 50)


def test_requirements_without_paging_has_no_limit():
    repo, database = repo_with([])
    repo.get_requirements("D.docx")
    sql, params = database.executed[0]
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
    nowhere = Database(lambda: "host=127.0.0.1 port=1 connect_timeout=1")
    try:
        assert nowhere.answers(timeout=0.3) is False
        assert repo_with()[0].check_connection() is True
    finally:
        nowhere.close()


def test_pictures_are_looked_up_by_document_and_wording():
    repo, database = repo_with([('A.docx', 'Zones', {'pictures': ['k'], 'from_picture': True}, None, 3)])
    assert repo.get_pictures([('A.docx', 'Zones'), ('B.docx', 'Tank')]) == {
        ('A.docx', 'Zones'): {'document_id': 3, 'pictures': ['k'], 'from_picture': True,
                              'comments': None}}
    assert database.executed[0][1][:2] == (['A.docx', 'B.docx'], ['Zones', 'Tank'])
    assert repo.get_pictures([]) == {} and len(database.executed) == 1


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

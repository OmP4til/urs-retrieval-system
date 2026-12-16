"""
The abbreviation lists that URS documents end with ("AHU - Air Handling Unit").

``extract_abbreviations`` reads them from a Word file, and ``AbbreviationStore`` keeps one unique
list across every document: each short form once for each meaning. They are collected only;
matching does not use them.

Two layouts are read:

* a table with an abbreviation column and a meaning column, one pair to a row;
* a table headed "Abbreviations" whose next row holds every short form in one cell and every
  meaning in the next, line for line.

The list lives in ``abbreviations`` in the job queue database (never the shared requirements
database). Created by ``scripts/migrate_jobs_schema.py``.

Light on purpose (python-docx is imported when a file is read), so anything may import it.
"""

import io
import re
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

Pair = Tuple[str, str]

_SHORT_HEADINGS = frozenset(("abbreviation", "abbreviations", "acronym", "acronyms", "short form",
                             "abbreviation acronym"))
_MEANING_HEADINGS = frozenset(("full form", "full name", "description", "expansion", "definition",
                               "meaning"))
MAX_SHORT_CHARS = 20
MAX_SHORT_WORDS = 4
MAX_MEANING_CHARS = 120

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS abbreviations (
    abbreviation   TEXT        NOT NULL,
    meaning        TEXT        NOT NULL,
    meaning_key    TEXT        NOT NULL,
    first_document TEXT        NOT NULL,
    first_seen     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (abbreviation, meaning_key)
)
"""


def _plain(text: str) -> str:
    """Lower case, letters and digits only, so "Full-Form:" and "full form" are the same words."""
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def meaning_key(meaning: str) -> str:
    """Two spellings of one meaning ("Cubic Feet per Minute", "cubic feet Per minute.") share it."""
    return _plain(meaning)


def _lines(text: str) -> List[str]:
    return [" ".join(line.split()) for line in (text or "").splitlines() if line.strip()]


def _is_pair(short: str, meaning: str) -> bool:
    return (0 < len(short) <= MAX_SHORT_CHARS
            and len(short.split()) <= MAX_SHORT_WORDS
            and 2 <= len(meaning) <= MAX_MEANING_CHARS
            and re.search(r"[A-Za-z]", meaning) is not None
            and short.lower() != meaning.lower()
            and _plain(short) not in _SHORT_HEADINGS)


def _pairs(short_cell: str, meaning_cell: str) -> List[Pair]:
    """The pairs in two cells. Unequal numbers of lines cannot be paired safely, so give none."""
    shorts, meanings = _lines(short_cell), _lines(meaning_cell)
    if len(shorts) != len(meanings):
        return []
    return [(s, m) for s, m in zip(shorts, meanings) if _is_pair(s, m)]


def pairs_from_table(rows: List[List[str]]) -> List[Pair]:
    """``rows`` is a table as text, one list of cells to a row. A table without the headings gives none."""
    for index, row in enumerate(rows):
        names = [_plain(cell) for cell in row]
        short = next((i for i, name in enumerate(names) if name in _SHORT_HEADINGS), None)
        if short is None:
            continue
        meaning = next((i for i, name in enumerate(names) if name in _MEANING_HEADINGS), None)
        found: List[Pair] = []
        if meaning is not None:
            for cells in rows[index + 1:]:
                if len(cells) > max(short, meaning):
                    found.extend(_pairs(cells[short], cells[meaning]))
        else:
            # A heading across the whole table: the lists are in the row under it, side by side.
            for cells in rows[index + 1:index + 3]:
                distinct = [c for i, c in enumerate(cells) if c.strip() and (i == 0 or c != cells[i - 1])]
                if len(distinct) >= 2 and len(_lines(distinct[-2])) > 1:
                    found.extend(_pairs(distinct[-2], distinct[-1]))
        return found
    return []


def _tables(table: Any) -> Iterable[Any]:
    yield table
    for row in table.rows:
        for cell in row.cells:
            for nested in cell.tables:
                yield from _tables(nested)


def extract_abbreviations(docx_bytes: bytes) -> List[Pair]:
    """Every pair in the file's abbreviation tables, each once, in the order first seen."""
    from docx import Document

    seen: Dict[Tuple[str, str], Pair] = {}
    for top in Document(io.BytesIO(docx_bytes)).tables:
        for table in _tables(top):
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            for short, meaning in pairs_from_table(rows):
                seen.setdefault((short, meaning_key(meaning)), (short, meaning))
    return list(seen.values())


# --------------------------------------------------------------------------- #
# Stores
# --------------------------------------------------------------------------- #
class AbbreviationStore:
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

    def add(self, pairs: Iterable[Pair], document_name: str) -> int:
        """Add what is not listed yet. Returns how many were new. Safe to run twice."""
        pairs = list(pairs)

        def work(conn):
            added = 0
            for short, meaning in pairs:
                added += conn.execute(
                    "INSERT INTO abbreviations (abbreviation, meaning, meaning_key, first_document) "
                    "VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING",
                    (short, meaning, meaning_key(meaning), document_name)).rowcount
            return added

        return self._run(work)

    def all(self) -> List[Dict[str, str]]:
        def work(conn):
            found = conn.execute("SELECT abbreviation, meaning, first_document FROM abbreviations "
                                 "ORDER BY lower(abbreviation), meaning").fetchall()
            return [{"abbreviation": a, "meaning": m, "first_document": d} for a, m, d in found]

        return self._run(work)


class InMemoryAbbreviationStore:
    """The same, in a dictionary (tests)."""

    def __init__(self):
        self._rows: Dict[Tuple[str, str], Dict[str, str]] = {}

    def apply_schema(self) -> None:
        pass

    def add(self, pairs: Iterable[Pair], document_name: str) -> int:
        before = len(self._rows)
        for short, meaning in pairs:
            self._rows.setdefault((short, meaning_key(meaning)), {
                "abbreviation": short, "meaning": meaning, "first_document": document_name})
        return len(self._rows) - before

    def all(self) -> List[Dict[str, str]]:
        return sorted(self._rows.values(), key=lambda r: (r["abbreviation"].lower(), r["meaning"]))

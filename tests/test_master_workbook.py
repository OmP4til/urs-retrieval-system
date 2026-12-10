"""
Tests for utils/master_workbook.py - reading the master database workbook with no model.

Small workbooks are written to a temporary folder; the real one is only read.

    python tests/test_master_workbook.py
"""

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from utils import master_workbook
from utils.master_workbook import (clear_statistics_cache, load_master_dataframe,
                                   read_master_statistics, statistics_of)


def write_workbook(path, rows, columns=("Point", "Comment", "Deviation Number"), sheet="Master_DB"):
    pd.DataFrame(rows, columns=list(columns)).to_excel(path, sheet_name=sheet, index=False)
    return Path(path)


ROWS = [
    ("Loading device shall lift the bin", "Agreed: supplied as standard.", "DEV-1"),
    ("  Padded requirement  ", "  padded response  ", "DEV-2"),
    ("No response yet", None, "DEV-3"),
    ("Blank response", "   ", "DEV-4"),
    (None, "orphan comment with no requirement", "DEV-5"),
    ("   ", "whitespace-only requirement", "DEV-6"),
]


def fresh():
    clear_statistics_cache()


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def test_rows_without_a_requirement_are_dropped_and_text_is_stripped():
    with tempfile.TemporaryDirectory() as tmp:
        df = load_master_dataframe(write_workbook(Path(tmp) / "m.xlsx", ROWS))
    assert list(df["requirement"]) == [
        "Loading device shall lift the bin", "Padded requirement", "No response yet", "Blank response"]
    assert df["response"].tolist()[1] == "padded response"


def test_a_missing_comment_becomes_an_empty_response():
    with tempfile.TemporaryDirectory() as tmp:
        df = load_master_dataframe(write_workbook(Path(tmp) / "m.xlsx", ROWS))
    assert df.set_index("requirement").loc["No response yet", "response"] == ""
    assert df.set_index("requirement").loc["Blank response", "response"] == ""


def test_the_workbooks_own_headings_are_renamed_for_the_code():
    with tempfile.TemporaryDirectory() as tmp:
        df = load_master_dataframe(write_workbook(Path(tmp) / "m.xlsx", ROWS,
                                                  columns=(" Point ", "Comment", "Deviation Number")))
    assert {"requirement", "response", "deviation_id"} <= set(df.columns)


def test_a_workbook_without_the_sheet_cannot_be_read():
    with tempfile.TemporaryDirectory() as tmp:
        path = write_workbook(Path(tmp) / "m.xlsx", ROWS, sheet="Something_Else")
        try:
            load_master_dataframe(path)
        except ValueError:
            return
    raise AssertionError("expected the missing sheet to raise")


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_statistics_count_answered_and_unanswered_rows():
    with tempfile.TemporaryDirectory() as tmp:
        stats = statistics_of(load_master_dataframe(write_workbook(Path(tmp) / "m.xlsx", ROWS)))
    assert stats == {"total_requirements": 4, "requirements_with_responses": 2,
                     "requirements_without_responses": 2, "unique_deviation_ids": 4}


def test_unique_deviation_ids_ignore_repeats():
    rows = [("a", "x", "DEV-1"), ("b", "y", "DEV-1"), ("c", "z", "DEV-2")]
    with tempfile.TemporaryDirectory() as tmp:
        stats = statistics_of(load_master_dataframe(write_workbook(Path(tmp) / "m.xlsx", rows)))
    assert stats["total_requirements"] == 3 and stats["unique_deviation_ids"] == 2


def test_a_workbook_without_deviation_numbers_reports_zero_ids():
    with tempfile.TemporaryDirectory() as tmp:
        df = load_master_dataframe(write_workbook(Path(tmp) / "m.xlsx", [("a", "x")], columns=("Point", "Comment")))
    assert statistics_of(df)["unique_deviation_ids"] == 0


def test_nothing_gives_all_zeros():
    zeros = {"total_requirements": 0, "requirements_with_responses": 0,
             "requirements_without_responses": 0, "unique_deviation_ids": 0}
    assert statistics_of(None) == zeros
    assert statistics_of(pd.DataFrame()) == zeros


def test_the_matchers_class_reports_exactly_what_the_shared_reader_does():
    """MasterDatabase.get_statistics delegates, so the sidebar and the API cannot disagree."""
    from utils.master_database import MasterDatabase
    with tempfile.TemporaryDirectory() as tmp:
        df = load_master_dataframe(write_workbook(Path(tmp) / "m.xlsx", ROWS))
    matcher = MasterDatabase.__new__(MasterDatabase)          # skip __init__, which loads the model
    matcher.df = df
    assert matcher.get_statistics() == statistics_of(df)


# --------------------------------------------------------------------------- #
# read_master_statistics: availability and caching
# --------------------------------------------------------------------------- #
def test_a_missing_file_is_reported_as_unavailable_not_as_an_error():
    fresh()
    stats = read_master_statistics("does/not/exist.xlsx")
    assert stats["available"] is False and stats["total_requirements"] == 0


def test_an_available_workbook_reports_its_counts():
    fresh()
    with tempfile.TemporaryDirectory() as tmp:
        stats = read_master_statistics(write_workbook(Path(tmp) / "m.xlsx", ROWS))
    assert stats["available"] is True and stats["total_requirements"] == 4


def test_an_unreadable_file_is_unavailable_and_recovers_once_it_is_fixed():
    fresh()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "m.xlsx"
        path.write_bytes(b"this is not a workbook")
        assert read_master_statistics(path)["available"] is False

        write_workbook(path, ROWS)                      # saved properly: must not stay "unavailable"
        assert read_master_statistics(path)["available"] is True


def test_the_workbook_is_read_once_until_it_changes():
    fresh()
    reads = []
    original = master_workbook.load_master_dataframe
    master_workbook.load_master_dataframe = lambda p: (reads.append(1), original(p))[1]
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = write_workbook(Path(tmp) / "m.xlsx", ROWS)
            for _ in range(5):
                read_master_statistics(path)
            assert len(reads) == 1

            time.sleep(0.05)
            write_workbook(path, ROWS + [("A brand new requirement", "answer", "DEV-9")])
            assert read_master_statistics(path)["total_requirements"] == 5
            assert len(reads) == 2
    finally:
        master_workbook.load_master_dataframe = original


def test_a_caller_cannot_corrupt_the_cache():
    fresh()
    with tempfile.TemporaryDirectory() as tmp:
        path = write_workbook(Path(tmp) / "m.xlsx", ROWS)
        first = read_master_statistics(path)
        first["total_requirements"] = 99999
        assert read_master_statistics(path)["total_requirements"] == 4


def test_the_real_workbook_reads_and_its_counts_add_up():
    from config import MASTER_DB_PATH
    if not Path(MASTER_DB_PATH).exists():
        return
    fresh()
    stats = read_master_statistics(MASTER_DB_PATH)
    assert stats["available"] is True and stats["total_requirements"] > 0
    assert stats["requirements_with_responses"] + stats["requirements_without_responses"] == stats["total_requirements"]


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

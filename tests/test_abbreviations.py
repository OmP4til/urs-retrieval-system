"""
Tests for utils/abbreviations.py and how an upload files a document's abbreviation list.

Word files are built here with python-docx. No model and no database is involved.

    python tests/test_abbreviations.py
"""

import io
import os
import sys
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import docx

from utils import ingest
from utils.abbreviations import (InMemoryAbbreviationStore, extract_abbreviations,
                                 pairs_from_table)


def word_file(*tables):
    document = docx.Document()
    for rows in tables:
        table = document.add_table(rows=len(rows), cols=len(rows[0]))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                table.cell(r, c).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_one_pair_to_a_row():
    rows = [["Sr. No.", "Acronym", "Description"], ["", "AHU", "Air Handling Unit"],
            ["", "BD", "Bulk Density"], ["", "%", "Percentage"]]
    assert extract_abbreviations(word_file(rows)) == [
        ("AHU", "Air Handling Unit"), ("BD", "Bulk Density"), ("%", "Percentage")]


def test_two_lists_side_by_side_under_one_heading():
    rows = [["11.0", "ABBREVIATIONS", "ABBREVIATIONS"],
            ["11.0", "QA\nWIP\nP & ID", "Quality Assurance\nWash In Place\nPiping and Instrumentation Diagram"]]
    assert extract_abbreviations(word_file(rows)) == [
        ("QA", "Quality Assurance"), ("WIP", "Wash In Place"),
        ("P & ID", "Piping and Instrumentation Diagram")]


def test_lists_of_different_lengths_are_not_guessed_at():
    rows = [["ABBREVIATIONS", "ABBREVIATIONS"], ["QA\nWIP\nIT", "Quality Assurance\nWash In Place"]]
    assert extract_abbreviations(word_file(rows)) == []


def test_other_tables_give_nothing():
    requirements = [["ID", "Description"], ["UR_A-01", "The system shall log every alarm."]]
    empty_list = [["Abbreviation", "Full Form"], ["", ""]]
    assert extract_abbreviations(word_file(requirements, empty_list)) == []


def test_cells_that_are_not_short_forms_are_left_out():
    rows = [["Abbreviation", "Full Form"],
            ["This whole sentence is not a short form at all", "Nothing"],
            ["NA", ""], ["PLC", "PLC"], ["12", "34"], ["HMI", "Human Machine Interface"]]
    assert pairs_from_table(rows) == [("HMI", "Human Machine Interface")]


def test_the_list_holds_each_meaning_once_and_every_different_meaning():
    store = InMemoryAbbreviationStore()
    assert store.add([("CFM", "Cubic Feet per Minute"), ("CIP", "Clean in Place")], "a.docx") == 2
    assert store.add([("CFM", "cubic feet Per minute."), ("CIP", "Cleaning Instruction Plan")], "b.docx") == 1
    assert [(r["abbreviation"], r["meaning"], r["first_document"]) for r in store.all()] == [
        ("CFM", "Cubic Feet per Minute", "a.docx"),
        ("CIP", "Clean in Place", "a.docx"),
        ("CIP", "Cleaning Instruction Plan", "b.docx")]


def test_reading_the_list_never_fails_an_upload():
    assert ingest._abbreviations(None, "x.pdf") == []
    assert ingest._abbreviations(b"this is not a Word file", "x.docx") == []


def test_an_upload_files_the_list_and_keeps_it_out_of_the_result():
    from test_jobs import make_services, put_upload, run_worker
    from utils import jobs

    rows = [["Abbreviation", "Full Form"], ["WIP", "Wash In Place"]]
    content = io.BytesIO(word_file(rows))
    document = docx.Document(content)
    for i in range(6):
        document.add_paragraph(f"The system shall record event number {i} with the user and time.")
    saved = io.BytesIO()
    document.save(saved)

    for broken in (False, True):
        store = InMemoryAbbreviationStore()
        if broken:
            def refuse(*args):
                raise RuntimeError("the database is down")
            store.add = refuse
        services = make_services(abbreviations=store)
        upload = put_upload(services, name="urs.docx", content=saved.getvalue())
        previous = jobs.set_services(services)
        try:
            from procrastinate.testing import InMemoryConnector
            with jobs.app.replace_connector(InMemoryConnector()):
                job_id = jobs.process_document.configure(queue=jobs.QUEUE_EXTRACT).defer(
                    upload=upload, document_name="urs.docx", mode="store")
                run_worker(jobs.QUEUE_EXTRACT)
        finally:
            jobs.set_services(previous)
        result = services.store.get_result(job_id)
        assert result is not None and "abbreviations" not in result, result
        assert store.all() == ([] if broken else [
            {"abbreviation": "WIP", "meaning": "Wash In Place", "first_document": "urs.docx"}])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {str(exc)[:500]}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

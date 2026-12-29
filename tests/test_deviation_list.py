"""
Tests for reading Glatt deviation lists (utils/deviation_list.py).

The files are built here, laid out like real ones: the customer in the page header, a page of
sales strategy, then a table with a column for Glatt's answers and one for internal comments.

    python tests/test_deviation_list.py
"""

import io
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
config.DOC_PARSER = "python-docx"

from docx import Document

from test_ingest import FakeVectorStore, processor
from utils.deviation_list import (english_part, find_customer, read_deviation_list,
                                  short_customer_name)
from utils.docx_responses import build_grid
from utils.ingest import IngestError, ingest_document
from utils.matching_service import match_requirements

HEADERS = ["No.", "Chapter\nHeadline", "Page", "Comment Glatt", "Commented by",
           "Internal comment\nnot to be forwarded to the customer"]
SECRET = "Margin is thin, offer the cheap pump"
ROWS = [
    ("1", "Propósito\nPurpose", "2", "-", "", ""),
    ("REQ-100", "El equipo debe tener una capacidad de 300 kg\n\n"
                "The machine must have a capacity of 300 kg.", "3", "Ok, we offer a 450 l pan (ar)", "", SECRET),
    ("REQ-101", "The spray pump shall be suitable for solvents.", "3",
     "Pump is mounted beside the machine (ar)\nNo spare pump in scope (mk)", "", ""),
    ("REQ-102", "The pan shall be fully perforated for drying.", "3", "Ok", "", ""),
    ("REQ-103", "The cabinet shall be placed outside the zone.", "4", "", "", SECRET),
    ("7", "Training of the operators", "4", "", "", SECRET),
]


def deviation_docx(rows=ROWS, headers=HEADERS, customer="Alpha Pharma - Unit 2, Pune", before=()):
    doc = Document()
    if customer:
        table = doc.sections[0].header.add_table(1, 2, doc.sections[0].page_width)
        table.cell(0, 0).text, table.cell(0, 1).text = "Customer name:", customer
    strategy = doc.add_table(rows=1, cols=1)
    strategy.cell(0, 0).text = "The strategy shall be the lowest price for this customer."
    for paragraph in before:
        doc.add_paragraph(paragraph)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    for r, row in enumerate([headers, *rows]):
        for c, text in enumerate(row):
            table.cell(r, c).text = text
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def ingest(content, mode="store"):
    store = FakeVectorStore()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "List.docx"
        path.write_bytes(content)
        return ingest_document(path, "List.docx", mode, processor(), store), store


# --------------------------------------------------------------------------- #
# The rows
# --------------------------------------------------------------------------- #
def test_each_requirement_carries_its_own_answer():
    found = read_deviation_list(deviation_docx())
    assert [(r.number, r.requirement, r.answer) for r in found.rows] == [
        ("REQ-100", "The machine must have a capacity of 300 kg.", "Ok, we offer a 450 l pan"),
        ("REQ-101", "The spray pump shall be suitable for solvents.",
         "Pump is mounted beside the machine No spare pump in scope"),
        ("REQ-102", "The pan shall be fully perforated for drying.", "Ok"),
        ("REQ-103", "The cabinet shall be placed outside the zone.", None),
    ]
    assert found.answered == 3 and found.without_wording == 0


def test_the_reviewers_initials_are_kept_as_the_author_and_not_in_the_answer():
    rows = read_deviation_list(deviation_docx()).rows
    assert [r.author for r in rows[:3]] == ["Glatt (ar)", "Glatt (ar, mk)", "Glatt"]
    kept = [("REQ-1", f"The machine shall have item number {i}.", "1", "Purified water (PW)", "", "")
            for i in range(3)]
    assert read_deviation_list(deviation_docx(kept)).rows[0].answer == "Purified water (PW)"


def test_nothing_internal_is_ever_stored():
    result, store = ingest(deviation_docx())
    stored = repr(store.pairs) + repr(result.get('by_category'))
    assert SECRET not in stored and "strategy" not in stored
    comments, _ = ingest(deviation_docx(), mode="comments")
    assert SECRET not in repr(comments) and comments['total_comments'] == 3


def test_an_internal_column_is_never_the_answer_column():
    doc = Document()
    table = doc.add_table(rows=4, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Requirement", "Internal comment Glatt"
    assert build_grid(table._tbl).answer is None


def test_a_heading_is_a_section_and_not_a_requirement():
    found = read_deviation_list(deviation_docx())
    assert found.rows[0].section == "1 Propósito Purpose"
    assert not any("Training" in r.requirement for r in found.rows)


def test_english_is_kept_only_when_it_follows_another_language():
    assert english_part(["Der Motor muss mit der Pumpe", "", "The motor must run with the pump"]) == [
        "The motor must run with the pump"]
    english = ["The motor must run with the pump", "and be quiet"]
    assert english_part(english) == english
    spanish = ["El motor debe funcionar con la bomba", "y ser silencioso para el operador"]
    assert english_part(spanish) == spanish


# --------------------------------------------------------------------------- #
# What is and is not a deviation list
# --------------------------------------------------------------------------- #
def test_an_ordinary_urs_is_left_to_the_ordinary_reader():
    prose = ["The machine shall be suitable for continuous use in a clean room. " * 3] * 8
    assert read_deviation_list(deviation_docx(before=prose)) is None
    empty = [(n, text, page, "", by, note) for n, text, page, _, by, note in ROWS]
    assert read_deviation_list(deviation_docx(empty)) is None
    other = ["No.", "Requirement", "Page", "Remarks", "By", "Date"]
    assert read_deviation_list(deviation_docx(headers=other)) is None


def test_a_list_with_only_clause_numbers_is_refused_with_the_reason():
    rows = [("", f"3.{i}", "Not considered in the initial scope of supply") for i in range(4)]
    content = deviation_docx(rows, ["S. N", "URS POINT", "Deviation/ Comment from Glatt"])
    assert read_deviation_list(content).without_wording == 4
    try:
        ingest(content)
    except IngestError as exc:
        assert "clause numbers" in str(exc)
    else:
        raise AssertionError("stored answers without their requirements")


def test_answers_without_wording_are_counted_beside_those_with():
    result, _ = ingest(deviation_docx([*ROWS, ("", "3.2", "5", "Not in scope", "", "")]))
    assert result['extracted'] == 4 and result['answers_without_wording'] == 1
    assert result['with_comments'] == 3 and result['total_comments'] == 3


# --------------------------------------------------------------------------- #
# Whose it is
# --------------------------------------------------------------------------- #
def test_the_customer_is_read_from_the_page_header():
    assert find_customer(io.BytesIO(deviation_docx())) == "Alpha Pharma"
    assert find_customer(io.BytesIO(deviation_docx(customer=None))) is None
    assert find_customer(io.BytesIO(b"not a Word file")) is None


def test_the_customer_can_be_a_line_of_text():
    content = deviation_docx(customer=None, before=["Client: Beta Labs, Pune"])
    assert find_customer(io.BytesIO(content)) == "Beta Labs"


def test_a_hyphen_inside_a_name_is_part_of_it():
    assert short_customer_name("Alpha-Beta Pharma – Unit 2") == "Alpha-Beta Pharma"


# --------------------------------------------------------------------------- #
# What it is for
# --------------------------------------------------------------------------- #
def test_the_same_customers_deviation_is_used_before_a_better_match_elsewhere():
    _, store = ingest(deviation_docx())
    ours = store.pairs[0]

    class Library:
        def search_similar_requirements(self, query, only_documents=None, **_):
            mine = {'requirement': ours['requirement']['text'], 'document_name': 'List.docx',
                    'comments': {'comments': ours['comments']}, 'similarity_score': 0.75}
            other = {'requirement': 'Capacity 300 kg', 'document_name': 'Other.docx',
                     'comments': {'comments': [{'text': 'No'}]}, 'similarity_score': 0.95}
            return [mine] if only_documents else [other, mine]

    preference = {'customer': 'Alpha Pharma', 'machine_types': [], 'machine_documents': [],
                  'customer_documents': ['List.docx'],
                  'customers_by_document': {'List.docx': 'Alpha Pharma', 'Other.docx': 'Beta'}}
    wanted = [{'text': 'Capacity shall be 300 kg'}]

    def match(who):
        return match_requirements(wanted, 'New.docx', vectorstore=Library(), preference=who).rows[0]

    row = match(preference)
    assert row.match_source == 'List.docx' and row.same_customer
    assert row.comments == "[Glatt (ar)] Ok, we offer a 450 l pan"
    # Another customer's document has nobody to prefer: the best score wins, labelled.
    row = match({**preference, 'customer': 'Gamma', 'customer_documents': []})
    assert row.match_source == 'Other.docx' and row.match_customer == 'Beta'


if __name__ == "__main__":
    failures = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            try:
                test()
                print(f"PASS  {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    sys.exit(1 if failures else 0)

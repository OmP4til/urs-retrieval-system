"""
Tests for how a Word document becomes requirement rows: utils/docling_parser.py and
RequirementStructurer.

The documents are built here with python-docx and read for real by Docling. No model and no
database is involved.

    python tests/test_extraction.py
"""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import docx

from utils import docling_parser
from utils.unlimited_ocr_processor import RequirementStructurer


def read(build):
    """The text Docling gives for a document that ``build(document)`` fills in."""
    document = docx.Document()
    build(document)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "urs.docx")
        document.save(path)
        return docling_parser.parse_document(path)


def table(document, rows):
    added = document.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            added.cell(r, c).text = value


def extract(text):
    return [r["text"] for r in RequirementStructurer().structure(text, "urs.docx")]


# --------------------------------------------------------------------------- #
# Reading: each thing once, in order
# --------------------------------------------------------------------------- #
def test_what_is_in_a_table_is_read_once():
    sentence = "The vessel shall be made of stainless steel 316L."
    text = read(lambda d: table(d, [["1", sentence]]))
    assert text.count(sentence) == 1, text


def test_a_document_is_read_in_its_own_order():
    def build(d):
        d.add_paragraph("The first paragraph shall come first in the text.")
        table(d, [["UR_A-01", "The table row shall come between the two paragraphs."]])
        d.add_paragraph("The last paragraph shall come after the table row.")

    text = read(build)
    first, row, last = (text.index(word) for word in ("first paragraph", "table row shall", "last paragraph"))
    assert first < row < last, text


def test_a_row_with_a_requirement_id_stays_on_one_line():
    cell = "Steam coil with SS304 MOC\nChilled water coil with copper MOC\nWith hydrotest feasibility."
    text = read(lambda d: table(d, [["UR_TR-230", "Coil", cell, "Mandatory"]]))
    line = next(line for line in text.splitlines() if "UR_TR-230" in line)
    assert "Chilled water coil" in line and "Mandatory" in line, text


def test_a_field_holding_a_list_stays_together_but_one_holding_sentences_does_not():
    materials = "All contact parts SS316L\nNon-contact parts SS304\nSeals in EPDM"
    sentences = "Doors shall be provided on two sides.\nGaskets shall be easy to remove."
    text = read(lambda d: table(d, [["Material of construction", ":", materials],
                                    ["Machine housing", ":", sentences]]))
    assert "All contact parts SS316L; Non-contact parts SS304; Seals in EPDM" in text, text
    assert "two sides.\nGaskets" in text, text
    rows = extract(text)
    assert any(r.startswith("Material of construction") and "EPDM" in r for r in rows), rows


# --------------------------------------------------------------------------- #
# Structuring: what is not a requirement
# --------------------------------------------------------------------------- #
def test_column_headings_are_not_requirements():
    for heading in ("Sr. No. | Document details | Required",
                    "Particulars | Requirement Description | Mandatory / Desirable | Vendor Comment",
                    "Document details | Required | ( / )",
                    "Function | Department | Name and Designation | Sign and Date"):
        assert extract(heading) == [], heading


def test_a_row_that_only_mentions_a_heading_word_is_kept():
    assert extract("Description | The system shall display the batch number.") != []
    assert extract("Details | Material of construction shall be SS316L") != []


def test_fields_naming_the_machine_are_not_requirements():
    for field in ("Preferred make | : | ACG", "Preferred model No. | : | Smart Coater 500",
                  "Required number | : | 1", "Name of equipment/System | : | Coating Machine",
                  "Supplier’s name | : | Example Pharma Technologies Private Limited."):
        assert extract(field) == [], field


def test_a_field_that_states_a_requirement_is_kept():
    rows = extract("Working area environment | : | Temperature shall be not more than 25°C")
    assert rows == ["Working area environment - Temperature shall be not more than 25°C"]


def test_a_make_column_in_a_requirement_table_is_not_a_form_field():
    assert extract("PLC | Make shall be Siemens or equivalent") != []
    assert extract("Make | Siemens make PLC is preferred for this line") != []


# --------------------------------------------------------------------------- #
# Structuring: nothing lost
# --------------------------------------------------------------------------- #
def test_a_row_too_long_to_be_one_requirement_is_split_and_keeps_its_label():
    sentences = [f"The system shall record event number {i} with the user and the time." for i in range(30)]
    line = "UR_SM-06 | Data storage | " + " ".join(sentences) + " | Mandatory"
    assert len(line) > RequirementStructurer.MAX_LEN

    rows = extract(line)

    assert all(r.startswith("UR_SM-06 - Data storage - ") for r in rows), rows[:3]
    for i in (0, 14, 29):
        assert any(f"event number {i} " in r for r in rows), i


def test_a_long_row_with_no_punctuation_is_cut_between_words_not_dropped():
    words = " ".join(f"item{i}" for i in range(400))
    rows = extract(f"UR_A-01 | The system shall list {words}")
    assert rows and all(len(r) <= RequirementStructurer.MAX_LEN for r in rows)
    joined = " ".join(rows)
    assert "item0 " in joined and "item399" in joined


def test_two_rows_that_start_the_same_are_both_kept():
    start = "The container shall be in place and sealed before the cycle starts, and " * 3
    rows = extract(f"1 | {start}the machine shall not start in auto mode\n\n"
                   f"2 | {start}an alarm shall sound")
    assert len(rows) == 2, len(rows)


def test_the_same_row_twice_is_kept_once():
    row = "1 | The system shall log every alarm with the user and time."
    assert len(extract(f"{row}\n\n{row}")) == 1


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {str(exc)[:600]}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

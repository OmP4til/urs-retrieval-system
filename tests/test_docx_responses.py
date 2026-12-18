"""
Tests for writing responses into a customer's Word file (utils/docx_responses.py).

The files are built here, laid out like real URS tables: a title row merged across the table, a
detail row with an empty "Vendor Remarks" cell, a number merged down over both.

    python tests/test_docx_responses.py
"""

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docx import Document

from utils.docx_responses import export, key_of, preview

TITLE = "Specification for material of construction"
DETAIL = "All product contact parts shall be SS 316 L with mirror finish."
HEADERS = ["S. No.", "Description", "Vendor Remarks", "WBL Remarks"]


def to_bytes(doc):
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def remarks_table(extra_rows=()):
    """The layout of a typical customer URS: header, then per item a merged title row and a detail row."""
    doc = Document()
    doc.add_paragraph("Annexure")
    rows = [(TITLE, DETAIL), *extra_rows]
    table = doc.add_table(rows=1 + 2 * len(rows), cols=4)
    for column, header in enumerate(HEADERS):
        table.cell(0, column).text = header
    for item, (title, detail) in enumerate(rows):
        top, bottom = 1 + 2 * item, 2 + 2 * item
        table.cell(top, 0).merge(table.cell(bottom, 0)).text = f"4.{item + 2}"
        table.cell(top, 1).merge(table.cell(top, 3)).text = title
        table.cell(bottom, 1).text = detail
    return doc, table


def requirement_list(*texts):
    return [{'id': 100 + i, 'text': text} for i, text in enumerate(texts)]


def answer(*pairs):
    return {100 + i: {'text': text, 'author': 'Om'} for i, text in pairs}


def cell_texts(file_bytes, table_index=0):
    table = Document(io.BytesIO(file_bytes)).tables[table_index]
    return {(r, c): table.cell(r, c).text for r in range(len(table.rows)) for c in range(len(table.columns))}


def comments_of(file_bytes):
    return [(c.author, c.text) for c in Document(io.BytesIO(file_bytes)).comments]


def test_a_response_goes_in_the_vendor_column_of_its_own_row():
    doc, _ = remarks_table()
    out, summary = export(to_bytes(doc), requirement_list(DETAIL), answer((0, "Complied.")))

    cells = cell_texts(out)
    assert cells[(2, 2)] == "Complied."                       # Vendor Remarks, detail row
    assert cells[(2, 3)] == ""                                # the customer's column is left alone
    assert summary['in_column'] == 1 and summary['columns'] == ["Vendor Remarks"]
    assert summary['as_comments'] == 0 and comments_of(out) == []


def test_a_requirement_in_a_merged_title_row_is_answered_in_the_row_below():
    doc, _ = remarks_table()
    out, summary = export(to_bytes(doc), requirement_list(TITLE), answer((0, "As per annexure.")))

    assert cell_texts(out)[(2, 2)] == "As per annexure."
    assert summary['in_column'] == 1 and summary['unplaced'] == []


def test_two_answers_for_one_cell_are_both_kept_and_a_second_run_adds_nothing():
    doc, _ = remarks_table()
    wanted = requirement_list(TITLE, DETAIL)
    out, _ = export(to_bytes(doc), wanted, answer((0, "First."), (1, "Second.")))
    assert cell_texts(out)[(2, 2)] == "First.\nSecond."

    again, summary = export(out, wanted, answer((0, "First."), (1, "Second.")))
    assert cell_texts(again)[(2, 2)] == "First.\nSecond." and summary['already_there'] == 2


def test_without_an_answer_column_the_response_becomes_a_word_comment():
    doc = Document()
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "S. No.", "Description"
    table.cell(1, 0).text, table.cell(1, 1).text = "1.1", DETAIL
    doc.add_paragraph("The control panel shall be located outside the processing room.")

    out, summary = export(
        to_bytes(doc),
        requirement_list(DETAIL, "The control panel shall be located outside the processing room."),
        answer((0, "Complied."), (1, "Panel is in the technical area.")))

    assert comments_of(out) == [("Om", "Complied."), ("Om", "Panel is in the technical area.")]
    assert summary['as_comments'] == 2 and summary['in_column'] == 0


def test_one_file_can_use_both_a_column_and_comments():
    doc, _ = remarks_table()
    free = "Operators shall be trained on the equipment before handover."
    doc.add_paragraph(free)
    out, summary = export(to_bytes(doc), requirement_list(DETAIL, free),
                          answer((0, "In the column."), (1, "In a comment.")))

    assert cell_texts(out)[(2, 2)] == "In the column."
    assert comments_of(out) == [("Om", "In a comment.")]
    assert summary['in_column'] == 1 and summary['as_comments'] == 1


def test_comments_can_be_asked_for_even_where_there_is_a_column():
    doc, _ = remarks_table()
    out, summary = export(to_bytes(doc), requirement_list(DETAIL), answer((0, "Complied.")),
                          style='comments')
    assert cell_texts(out)[(2, 2)] == "" and comments_of(out) == [("Om", "Complied.")]
    assert summary['as_comments'] == 1


def table_with_headers(headers, rows=4):
    doc = Document()
    table = doc.add_table(rows=rows, cols=len(headers))
    for column, header in enumerate(headers):
        table.cell(0, column).text = header
    table.cell(1, 1).text = DETAIL
    return doc, table


def test_a_header_that_is_only_remarks_counts_when_it_is_the_only_one_and_still_empty():
    doc, _ = table_with_headers(["No.", "Description", "Remarks"])
    out, _ = export(to_bytes(doc), requirement_list(DETAIL), answer((0, "Complied.")))
    assert cell_texts(out)[(1, 2)] == "Complied."

    doc, _ = table_with_headers(["No.", "Description", "Remarks", "Remarks"])
    out, summary = export(to_bytes(doc), requirement_list(DETAIL), answer((0, "Complied.")))
    assert summary['in_column'] == 0 and summary['as_comments'] == 1       # two candidates: no guessing


def test_a_remarks_column_that_is_already_filled_in_is_somebody_elses():
    doc, table = table_with_headers(["No.", "Description", "Comments"])
    for row in (1, 2, 3):
        table.cell(row, 2).text = "The customer's own note"
    out, summary = export(to_bytes(doc), requirement_list(DETAIL), answer((0, "Complied.")))
    assert summary['in_column'] == 0 and summary['as_comments'] == 1


def test_a_long_cell_that_mentions_a_supplier_is_not_a_header():
    doc, _ = table_with_headers(["No.", "Description", "The supplier shall confirm each point below in writing"])
    out, summary = export(to_bytes(doc), requirement_list(DETAIL), answer((0, "Complied.")))
    assert summary['in_column'] == 0 and summary['as_comments'] == 1


def test_a_requirement_that_is_not_in_the_file_is_reported_not_guessed():
    doc, _ = remarks_table()
    out, summary = export(to_bytes(doc), requirement_list("Something never written in this file at all"),
                          answer((0, "Complied.")))
    assert summary['unplaced'] == [{'requirement_id': 100, 'reason': 'Not found in the Word file.'}]
    assert comments_of(out) == [] and cell_texts(out)[(2, 2)] == ""


def test_punctuation_and_a_heading_in_front_do_not_stop_it_being_found():
    doc = Document()
    doc.add_paragraph("CIP unit should be able to supply Portable Water ( Hot and Ambient) , Purified Water.")
    stored = "Cleaning CIP unit should be able to supply Portable Water (Hot and Ambient), Purified Water"
    out, summary = export(to_bytes(doc), requirement_list(stored), answer((0, "Complied.")))
    assert summary['as_comments'] == 1 and comments_of(out) == [("Om", "Complied.")]


def test_a_table_row_read_as_its_cells_joined_in_another_order_is_still_found():
    doc, table = table_with_headers(["No.", "Description", "Value"])
    table.cell(2, 1).text, table.cell(2, 2).text = "Maximum operating temperature", "25 +5 C"
    out, summary = export(to_bytes(doc), requirement_list("25 +5 C Maximum operating temperature"),
                          answer((0, "Noted.")))
    assert summary['unplaced'] == [] and comments_of(out) == [("Om", "Noted.")]


def test_the_same_sentence_twice_is_found_in_the_order_stored():
    sentence = "The equipment shall be supplied with a CE certificate and test report."
    doc = Document()
    doc.add_paragraph(sentence)
    doc.add_paragraph("Something in between that is not a requirement at all, really.")
    doc.add_paragraph(sentence)
    out, _ = export(to_bytes(doc), requirement_list(sentence, sentence),
                    answer((0, "first"), (1, "second")))

    reopened = Document(io.BytesIO(out))
    first, middle, last = reopened.paragraphs
    assert first._p.xml.count('commentRangeStart') == 1
    assert middle._p.xml.count('commentRangeStart') == 0
    assert last._p.xml.count('commentRangeStart') == 1
    assert [text for _, text in comments_of(out)] == ["first", "second"]


def test_existing_comments_are_kept():
    doc = Document()
    paragraph = doc.add_paragraph("The vessel shall be designed for a pressure of 6 bar.")
    doc.add_comment(runs=paragraph.runs, text="Customer note", author="Customer", initials="C")
    other = doc.add_paragraph("Product contact parts shall be SS 316 L with mirror finish.")
    out, _ = export(to_bytes(doc), requirement_list("Product contact parts shall be SS 316 L with mirror finish."),
                    answer((0, "Complied.")))
    assert comments_of(out) == [("Customer", "Customer note"), ("Om", "Complied.")]


def test_preview_reports_the_same_as_export_without_changing_anything():
    doc, _ = remarks_table()
    original = to_bytes(doc)
    wanted, given = requirement_list(DETAIL, "Not in the file whatsoever, honestly"), answer(
        (0, "Complied."), (1, "Nope."))
    shown = preview(original, wanted, given)
    _, done = export(original, wanted, given)
    assert shown == done and shown['responses'] == 2 and len(shown['unplaced']) == 1


def test_key_ignores_punctuation_spacing_and_case():
    assert key_of("SS 316-L, (mirror) finish.") == key_of("ss316l mirror  finish")


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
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

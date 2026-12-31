#!/usr/bin/env python3
"""
Which requirement a Word comment goes to (utils/comment_places.py), with real .docx files.

Usage:
    python tests/test_comment_places.py
"""

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from utils.comment_places import read_places
from utils.unlimited_ocr_processor import (RequirementStructurer, _load_docx_comments,
                                           pair_word_comments)


def comment(doc, paragraphs, text, author="Glatt"):
    """A comment on everything from the first paragraph to the last."""
    doc.add_comment(runs=[paragraphs[0].runs[0], paragraphs[-1].runs[-1]], text=text, author=author)


def table(doc, rows):
    """Each cell is a string, or a list of paragraphs."""
    grid = doc.add_table(rows=len(rows), cols=len(rows[0]))
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            for n, line in enumerate([cell] if isinstance(cell, str) else cell):
                p = grid.cell(r, c).paragraphs[0] if n == 0 else grid.cell(r, c).add_paragraph()
                p.add_run(line)
    return grid


def pair(doc, requirements):
    """{requirement text: [comments]} in order, how many were attached, and what was left."""
    out = io.BytesIO()
    doc.save(out)
    raw = out.getvalue()
    make = RequirementStructurer().requirement
    pairs = [{'requirement': make(text, "Spec.docx", n), 'comments': []}
             for n, text in enumerate(requirements, 1)]
    attached, left = pair_word_comments(pairs, _load_docx_comments(raw), raw, "Spec.docx")
    assert [p['requirement']['id'] for p in pairs][:1] in ([], ['UOCR_REQ_001'])
    assert len({p['requirement']['id'] for p in pairs}) == len(pairs)
    return ([(p['requirement']['text'], [c['comment_text'] for c in p['comments']]) for p in pairs],
            attached, left)


def test_a_comment_on_a_whole_cell_goes_to_the_requirement_made_of_the_row():
    doc = Document()
    grid = table(doc, [["4.2", "Standards", "The mixer shall follow the listed standards."],
                       ["4.3", "Noise", "The mixer shall be quieter than 80 dB."]])
    comment(doc, grid.cell(0, 2).paragraphs, "Listed in our offer.")
    wanted = ["4.2 - Standards - The mixer shall follow the listed standards",
              "4.3 - Noise - The mixer shall be quieter than 80 dB"]
    assert pair(doc, wanted) == ([(wanted[0], ["Listed in our offer."]), (wanted[1], [])], 1, [])


def test_a_comment_on_a_short_value_goes_to_its_row():
    doc = Document()
    grid = table(doc, [["5.1", "Inlet air", "20 - 80 C"], ["5.2", "Motors shall be sealed", "Yes"]])
    comment(doc, grid.cell(0, 2).paragraphs, "Up to 90 C.")
    comment(doc, grid.cell(1, 0).paragraphs, "Agreed.")
    # "Yes" is not kept in the requirement, so its words are not in one piece in the row.
    wanted = ["5.1 - Inlet air - 20 - 80 C", "5.2 - Motors shall be sealed"]
    assert pair(doc, wanted)[0] == [(wanted[0], ["Up to 90 C."]), (wanted[1], ["Agreed."])]


def test_the_same_words_in_two_tables_are_told_apart_by_place():
    doc = Document()
    first = table(doc, [["Cooling water 7 C", "Operating pressure required"]])
    doc.add_paragraph("Between the tables.")
    second = table(doc, [["Steam 120 C", "Operating pressure required"]])
    comment(doc, first.cell(0, 1).paragraphs, "4 bar")
    comment(doc, second.cell(0, 1).paragraphs, "3 bar")
    wanted = ["Cooling water 7 C - Operating pressure required",
              "Steam 120 C - Operating pressure required"]
    assert pair(doc, wanted)[0] == [(wanted[0], ["4 bar"]), (wanted[1], ["3 bar"])]


def test_a_commented_line_that_was_no_requirement_becomes_one_where_it_stands():
    doc = Document()
    grid = table(doc, [["5.1", "Doors shall close by themselves", "Yes"],
                       ["5.2", "Mixer speed", "in rpm"],
                       ["5.3", "Lids shall be locked", "Yes"]])
    comment(doc, grid.cell(1, 2).paragraphs, "5 to 20 rpm")
    found, attached, left = pair(doc, ["5.1 - Doors shall close by themselves",
                                       "5.3 - Lids shall be locked"])
    assert found[1] == ("5.2 - Mixer speed - in rpm", ["5 to 20 rpm"]) and len(found) == 3
    assert attached == 1 and left == []


def test_a_short_line_in_a_long_cell_keeps_the_label_of_its_row():
    doc = Document()
    grid = table(doc, [["3.3", "Equipment", ["Mixing tank", "- Stirrer"]]])
    comment(doc, [grid.cell(0, 2).paragraphs[1]], "Not in scope")
    comment(doc, [grid.cell(0, 2).paragraphs[1]], "Offered as an option")
    assert pair(doc, [])[0] == [("3.3 - Equipment - Stirrer", ["Not in scope", "Offered as an option"])]


def test_a_comment_over_several_requirements_goes_to_each_and_no_further():
    doc = Document()
    texts = ["The housing shall be made of steel.", "The drum shall be polished inside.",
             "The door shall have a window."]
    lines = [doc.add_paragraph(text) for text in texts]
    for p in lines:
        p.runs[0].text = p.text
    comment(doc, lines[:2], "Steel 316L.")
    wanted = [text.rstrip(".") for text in texts]
    assert [said for _, said in pair(doc, wanted)[0]] == [["Steel 316L."], ["Steel 316L."], []]


def test_what_the_place_cannot_settle_is_reported_and_not_guessed():
    doc = Document()
    logo = doc.add_paragraph("Logo")
    repeated = [doc.add_paragraph("Temperature required for operation") for _ in range(2)]
    comment(doc, [logo], "Which logo?")
    comment(doc, [repeated[1]], "6 C")
    # One requirement stands for both lines, and the comment is on only one of them.
    found, attached, left = pair(doc, ["Temperature required for operation"])
    assert found == [("Temperature required for operation", [])] and attached == 0
    assert left == [{"on": "Logo", "comment": "Which logo?"},
                    {"on": "Temperature required for operation", "comment": "6 C"}]
    # Nor does a line that stands twice become a requirement with the answer to one of them.
    assert pair(doc, [])[0] == []


def test_a_comment_at_a_point_is_on_its_paragraph():
    doc = Document()
    p = doc.add_paragraph("The mixer shall have an emergency stop.")
    comment(doc, [p], "Two are fitted.")
    for mark in list(doc.element.body.iter(qn("w:commentRangeStart"), qn("w:commentRangeEnd"))):
        mark.getparent().remove(mark)
    assert pair(doc, ["The mixer shall have an emergency stop"])[0][0][1] == ["Two are fitted."]


def test_the_second_copy_of_a_text_box_is_not_a_second_place():
    doc = Document()
    p = doc.add_paragraph("The mixer shall have an emergency stop.")
    copy = OxmlElement("w:p")
    run, text = OxmlElement("w:r"), OxmlElement("w:t")
    text.text = "The mixer shall have an emergency stop."
    run.append(text)
    copy.append(run)
    fallback = copy.makeelement(
        "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback", {})
    fallback.append(copy)
    p._p.append(fallback)
    out = io.BytesIO()
    doc.save(out)
    assert len(read_places(out.getvalue()).find("The mixer shall have an emergency stop")) == 1


def test_a_file_that_cannot_be_followed_falls_back_to_the_wording():
    make = RequirementStructurer().requirement
    pairs = [{'requirement': make("The mixer shall have an emergency stop", "S", 1), 'comments': []}]
    said = {"The mixer shall have an emergency stop.": [{'id': '1', 'text': "Yes.", 'author': "Glatt"}]}
    for raw in (None, b"not a zip"):
        pairs[0]['comments'] = []
        assert pair_word_comments(pairs, said, raw, "S.docx") == (1, [])
        assert pairs[0]['comments'][0]['comment_text'] == "Yes."


class FakeCursor:
    def __init__(self, rows):
        self.rows, self.updates = rows, {}

    def execute(self, sql, params):
        if sql.startswith("UPDATE"):
            self.updates[params[2]] = (params[0], params[1].adapted)

    def fetchall(self):
        return self.rows

    def close(self):
        pass


def read_again(rows, pairs):
    """Store ``pairs`` for a document that already has ``rows``: (inserted, updates, stats)."""
    import utils.postgres_vectorstore_gemini as store
    cursor, inserted = FakeCursor(rows), []
    library = object.__new__(store.PostgresVectorStoreGemini)
    library.connection_params = {}
    library._existing_requirement_keys = lambda *_: {library._requirement_key(r[1]) for r in rows}
    library._embed_texts = lambda cur, texts: [[0.0] for _ in texts]
    originals = store.psycopg2.connect, store.execute_values
    store.psycopg2.connect = lambda **_: SimpleNamespace(
        cursor=lambda: cursor, commit=lambda: None, close=lambda: None)
    store.execute_values = lambda cur, sql, values, **_: inserted.extend(values)
    try:
        assert library.add_requirements_with_individual_comments(
            [{'requirement': {'text': text, **fields},
              'comments': [{'comment_text': c, 'author': "Glatt"} for c in said]}
             for text, said, fields in pairs], "Spec.docx")
    finally:
        store.psycopg2.connect, store.execute_values = originals
    return inserted, cursor.updates, library.last_add_stats


def stored(text):
    return json.dumps({'comments': [{'comment_text': text, 'author': "Glatt"}]})


def test_reading_a_stored_file_again_updates_its_comments_and_keeps_the_rows():
    rows = [(1, "Steam pressure required", stored("wrong"), {'category': "x"}),
            (2, "Water pressure required", stored("copied here"), {}),
            (3, "Noise level required", stored("80 dB"), {}),
            (4, "Not read this time", stored("kept"), {})]
    inserted, updates, stats = read_again(rows, [
        ("Steam pressure required", ["3 bar"], {'pictures': ['a'], 'from_picture': True}),
        ("Water pressure required", [], {}),
        ("Noise level required", ["80 dB"], {}),
        ("A new requirement", ["Yes"], {})])
    assert [row[0] for row in inserted] == ["A new requirement"]
    assert set(updates) == {1, 2} and stats == {'added': 1, 'skipped': 3, 'updated': 2, 'total': 4}
    assert json.loads(updates[1][0])['comments'][0]['comment_text'] == "3 bar"
    assert updates[1][1] == {'category': "x", 'pictures': ['a'], 'from_picture': True}
    assert updates[2][0] is None


def test_a_reading_without_any_comment_clears_none():
    rows = [(1, "Steam pressure required", stored("3 bar"), {})]
    assert read_again(rows, [("Steam pressure required", [], {})])[1] == {}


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

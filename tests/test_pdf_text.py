"""
Tests for reading a PDF that contains its own text (utils/pdf_text.py): what is read, which comments
go where, and which PDFs are left to the OCR model. The PDFs are drawn here with PyMuPDF. No model.

Run:  python tests/test_pdf_text.py
"""
import sys
import tempfile
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import ingest  # noqa: E402
from utils.pdf_text import needs_ocr, read_pdf  # noqa: E402
from utils.unlimited_ocr_processor import RequirementStructurer, UnlimitedOCRProcessor  # noqa: E402

FILLER = "The supplier shall deliver the complete documentation of the machine in English."


def draw_table(page, top, rows, widths=(100, 340), height=40):
    """A ruled table. A cell is a list of lines."""
    left, right = 72, 72 + sum(widths)
    for i in range(len(rows) + 1):
        page.draw_line((left, top + i * height), (right, top + i * height))
    x = left
    for width in (0, *widths):
        x += width
        page.draw_line((x, top), (x, top + len(rows) * height))
    for i, row in enumerate(rows):
        x = left
        for cell, width in zip(row, widths):
            for n, line in enumerate(cell):
                page.insert_text((x + 4, top + i * height + 12 + n * 12), line, fontsize=9)
            x += width


def highlight(page, words, comment, author="Asha"):
    note = page.add_highlight_annot(page.search_for(words, quads=True)[0])
    note.set_info(content=comment, title=author)
    note.update()
    return note


def save(tmp, doc, name="source.pdf"):
    path = Path(tmp) / name
    doc.save(str(path))
    doc.close()
    return path


def read(draw, pages=1):
    """Draw a PDF with ``draw(list of pages)`` and read it."""
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page()
    draw([doc[i] for i in range(pages)])
    with tempfile.TemporaryDirectory() as tmp:
        return read_pdf(save(tmp, doc))


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def test_wrapped_lines_are_one_paragraph_and_a_heading_stands_alone():
    def draw(pages):
        for n, line in enumerate(["2. SCOPE", "The machine shall have an inlet air temperature that can be",
                                  "set between 40 and 80 degrees."]):
            pages[0].insert_text((72, 100 + n * 14), line, fontsize=11)
    lines = read(draw).text.split("\n\n")
    assert lines == ["2. SCOPE", "The machine shall have an inlet air temperature that can be "
                                 "set between 40 and 80 degrees."], lines


def test_a_table_row_is_one_line_with_its_cells_apart():
    def draw(pages):
        draw_table(pages[0], 100, [[["URS ID"], ["Requirements"]],
                                   [["URS-DE-1.01"], ["The bowl shall be made", "of stainless steel 316L."]]])
    assert "URS-DE-1.01 | The bowl shall be made of stainless steel 316L." in read(draw).text.split("\n\n")


def test_a_row_cut_by_the_end_of_the_page_is_put_back_together():
    def draw(pages):
        head = [["URS ID"], ["Requirements"]]
        draw_table(pages[0], 600, [head, [["URS-DE-1.01"], ["The bowl shall be made"]]])
        draw_table(pages[1], 72, [head, [[], ["of stainless steel 316L."]],
                                  [["URS-DE-1.02"], ["The door shall be interlocked."]]])
    lines = read(draw, 2).text.split("\n\n")
    assert lines == ["URS ID | Requirements", "URS-DE-1.01 | The bowl shall be made of stainless steel 316L.",
                     "URS-DE-1.02 | The door shall be interlocked."], lines


def test_page_headers_and_footers_are_left_out():
    def draw(pages):
        for n, page in enumerate(pages, 1):
            page.insert_text((72, 40), "ACME PHARMA LTD.")
            page.insert_text((72, 800), f"Page {n} of {len(pages)}")
            page.insert_text((72, 200), f"The machine shall have the function called {'abcd'[n - 1] * 5}.")
    text = read(draw, 4).text
    assert "ACME" not in text and "Page" not in text and text.count("The machine shall") == 4


# --------------------------------------------------------------------------- #
# Comments
# --------------------------------------------------------------------------- #
def test_a_comment_belongs_to_the_words_it_marks_and_keeps_its_author():
    def draw(pages):
        pages[0].insert_text((72, 100), "The bowl shall be made of stainless steel 316L.")
        pages[0].insert_text((72, 160), FILLER)
        highlight(pages[0], "stainless steel 316L", "Complied")
    comments = read(draw).comments
    assert list(comments) == ["stainless steel 316L."], comments
    [comment] = comments["stainless steel 316L."]
    assert (comment['text'], comment['author']) == ("Complied", "Asha")


def test_a_comment_on_a_short_or_repeated_text_goes_to_the_row_it_stands_in():
    def draw(pages):
        draw_table(pages[0], 100, [[["URS-DE-1.01"], ["The mixer shall have an access door."]],
                                   [["URS-DE-1.02"], ["The dryer shall have an access door."]]])
        quads = pages[0].search_for("have an access door", quads=True)
        note = pages[0].add_highlight_annot(quads[1])
        note.set_info(content="Not in scope", title="Asha")
        note.update()
        highlight(pages[0], "mixer", "GSF 300")
    comments = {anchor: [c['text'] for c in found] for anchor, found in read(draw).comments.items()}
    assert comments == {"URS-DE-1.01 | The mixer shall have an access door.": ["GSF 300"],
                        "URS-DE-1.02 | The dryer shall have an access door.": ["Not in scope"]}, comments


def test_a_reply_goes_where_the_comment_it_answers_is_and_a_loose_note_nowhere():
    def draw(pages):
        page = pages[0]
        page.insert_text((72, 100), "The bowl shall be made of stainless steel 316L.")
        first = highlight(page, "stainless steel 316L", "Which grade?")
        reply = page.add_text_annot((400, 90), "316L as asked")
        reply.set_irt_xref(first.xref)
        page.add_text_annot((400, 300), "A note beside the text")
    comments = read(draw).comments
    assert [c['text'] for found in comments.values() for c in found] == ["Which grade?", "316L as asked"]


# --------------------------------------------------------------------------- #
# Which PDFs need the OCR model
# --------------------------------------------------------------------------- #
def picture(page, box):
    pixels = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 60, 80), False)
    pixels.clear_with(200)
    page.insert_image(box, pixmap=pixels)


def ocr_needed(draw, pages=1):
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page()
    draw(doc)
    with tempfile.TemporaryDirectory() as tmp:
        path = save(tmp, doc)
        needed = needs_ocr(path)
        assert (read_pdf(path) is None) == needed          # the two must never disagree
        return needed


def test_text_with_a_logo_and_an_empty_page_needs_no_ocr():
    def draw(doc):
        doc[0].insert_text((72, 200), FILLER)
        picture(doc[0], fitz.Rect(72, 30, 150, 70))
    assert not ocr_needed(draw, 2)


def test_one_scanned_page_sends_the_whole_pdf_to_ocr():
    def draw(doc):
        doc[0].insert_text((72, 200), FILLER)
        picture(doc[1], fitz.Rect(100, 100, 400, 500))
    assert ocr_needed(draw, 2)


def test_a_scan_with_hidden_text_behind_it_is_still_a_scan():
    def draw(doc):
        doc[0].insert_text((72, 200), FILLER, render_mode=3)
        picture(doc[0], doc[0].rect)
    assert ocr_needed(draw)


def test_an_empty_or_broken_pdf_is_left_to_the_ocr_path():
    assert ocr_needed(lambda doc: None)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "broken.pdf"
        path.write_bytes(b"%PDF-1.7 nothing here")
        assert needs_ocr(path) and read_pdf(path) is None


# --------------------------------------------------------------------------- #
# Through the pipeline
# --------------------------------------------------------------------------- #
class NoOcr(UnlimitedOCRProcessor):
    def __init__(self):
        super().__init__(lazy=True)

    def load(self):
        raise AssertionError("the OCR model was loaded")

    def parse_document(self, *args, **kwargs):
        raise AssertionError("the OCR model was used")


class Store:
    def add_requirements_with_individual_comments(self, requirement_comment_pairs, document_name):
        self.pairs = requirement_comment_pairs
        return True


def test_a_text_pdf_is_stored_with_its_comments_and_without_the_ocr_model():
    doc = fitz.open()
    draw_table(doc.new_page(), 100, [[["URS-DE-1.01"], ["The bowl shall be made of stainless steel 316L."]],
                                     [["URS-DE-1.02"], ["Control system:", "Central PLC with HMI"]]])
    highlight(doc[0], "Central PLC with HMI", "Siemens S7-1500")
    with tempfile.TemporaryDirectory() as tmp:
        path, store = save(tmp, doc), Store()
        result = ingest.ingest_document(path, "Spec.pdf", "store", NoOcr(), store)
        only_comments = ingest.ingest_document(path, "Spec.pdf", "comments", NoOcr(), None)

    found = {p['requirement']['text']: [c['comment_text'] for c in p['comments']] for p in store.pairs}
    assert found == {"URS-DE-1.01 - The bowl shall be made of stainless steel 316L": [],
                     "URS-DE-1.02 - Control system: Central PLC with HMI": ["Siemens S7-1500"]}, found
    assert result['total_comments'] == 1 and result['docx_bytes'] is None
    assert only_comments['total_comments'] == 1 and only_comments['authors'] == ["Asha"]


def test_a_numbered_row_is_a_requirement_whatever_its_words():
    rows = ["URS-DE-1.13 | Control System: Central PLC", "4 | UR_FR-79 | Data storage",
            "SOP/QA/014 | Qualification of Facility", "Head of Engineering | Mostafa"]
    texts = [r['text'] for r in RequirementStructurer().structure("\n".join(rows), "x")]
    assert texts == ["URS-DE-1.13 - Control System: Central PLC", "UR_FR-79 - Data storage"], texts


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

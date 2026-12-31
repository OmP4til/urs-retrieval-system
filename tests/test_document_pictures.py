"""
Tests for reading the pictures in Word files (utils/docx_pictures.py, picture_text.py,
document_pictures.py, picture_refs.py).

The Windows text reader is replaced by fixed words, except in the last test, which reads one drawn
line with the real one and is skipped where there is none.

    python tests/test_document_pictures.py
"""

import io
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
config.DOC_PARSER = "python-docx"

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image, ImageDraw, ImageFont

from test_ingest import FakeVectorStore, processor
from utils import document_pictures, picture_text
from utils.docx_pictures import MAX_PIXELS, Picture, all_pictures, open_picture, picture_as_png
from utils.document_pictures import SEE_PICTURE, DocumentPictures
from utils.ingest import ingest_document
from utils.picture_refs import add_match_pictures, picture_ref
from utils.picture_text import DRAWING, TEXT, UNOPENED, UNREAD, PictureText, Word, read_pictures


def png(colour="white", size=(200, 100)):
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, "PNG")
    return out.getvalue()


SCREENSHOT, DRAWN, SECRET, LOGO = png("navy"), png("green"), png("red"), png("gold")
SAYS = {SCREENSHOT: PictureText(TEXT, ["1. | Mixing tank | The tank shall hold 300 litres of water."]),
        DRAWN: PictureText(DRAWING),
        SECRET: PictureText(TEXT, ["Margin is thin, offer the cheap pump to this customer."]),
        LOGO: PictureText(DRAWING)}


class reading:
    """Within it, pictures say what ``SAYS`` has for them (or what ``answers`` has)."""

    def __init__(self, answers=SAYS):
        self.answers = answers

    def __enter__(self):
        self.original = document_pictures.read_pictures
        document_pictures.read_pictures = lambda pictures: {
            p.key: self.answers[p.content] for p in pictures if p.content in self.answers}

    def __exit__(self, *_):
        document_pictures.read_pictures = self.original


def put(place, content):
    """A picture at the end of a paragraph or a cell."""
    paragraph = place.paragraphs[-1] if hasattr(place, "paragraphs") else place
    return paragraph.add_run().add_picture(io.BytesIO(content), width=Inches(1))


def saved(doc):
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def ingest(content, mode="store"):
    store = FakeVectorStore()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "File.docx"
        path.write_bytes(content)
        return ingest_document(path, "File.docx", mode, processor(), store), store


def pairs(store):
    return {p['requirement']['text']: p for p in store.pairs}


# --------------------------------------------------------------------------- #
# From loose words to rows
# --------------------------------------------------------------------------- #
def ruled_table():
    """Two rows, three columns, drawn at the size the reader works at."""
    page = Image.new("L", (1240, 340), 255)
    draw = ImageDraw.Draw(page)
    for y in (20, 170, 319):
        draw.line((20, y, 1219, y), fill=0, width=3)
    for x in (20, 160, 560, 1219):
        draw.line((x, 20, x, 319), fill=0, width=3)
    return page, draw


def words_in(draw, *items):
    out = []
    for text, x, y in items:
        for part in text.split():
            box = (x, y, x + 20 * len(part), y + 30)
            for left in range(box[0], box[2], 20):                   # a bar for each letter
                draw.rectangle((left, y, left + 11, y + 30), fill=0)
            out.append(Word(part, box))
            x = box[2] + 14
    return out


def test_the_cells_of_a_pasted_table_go_back_into_rows():
    page, draw = ruled_table()
    # As the reader returns them: column by column.
    words = words_in(draw, ("1.", 40, 60), ("2.", 40, 220), ("Mixing tank", 180, 60),
                     ("Surface", 180, 220), ("Shall hold 300", 580, 40), ("litres", 580, 100),
                     ("Shall be smooth", 580, 220))
    found = picture_text._understand(page, words)
    assert found == PictureText(TEXT, ["1. | Mixing tank | Shall hold 300 litres",
                                       "2. | Surface | Shall be smooth"])
    assert found.text == "1. | Mixing tank | Shall hold 300 litres; 2. | Surface | Shall be smooth"


def test_the_headings_of_a_numbered_table_are_not_a_requirement():
    page, draw = ruled_table()
    words = words_in(draw, ("No.", 40, 60), ("Parameters", 180, 60), ("Specification", 580, 60),
                     ("1.", 40, 220), ("Surface", 180, 220), ("Shall be smooth", 580, 220))
    assert picture_text._understand(page, words).rows == ["1. | Surface | Shall be smooth"]


def test_a_sign_that_was_not_read_leaves_a_mark():
    page = Image.new("L", (1000, 120), 255)
    draw = ImageDraw.Draw(page)
    before = words_in(draw, ("Surface finish Ra", 40, 40))
    after = words_in(draw, ("0.4pm", 520, 40))
    draw.rectangle((450, 42, 480, 68), fill=0)                       # ink no word accounts for
    assert picture_text._understand(page, before + after).rows == ["Surface finish Ra [?] 0.4 µm"]


def test_a_drawing_with_a_few_labels_is_not_text():
    page = Image.new("L", (1000, 800), 255)
    draw = ImageDraw.Draw(page)
    words = words_in(draw, ("Zone two", 40, 40), ("Machine room", 500, 600))
    for step in range(0, 400, 40):
        draw.ellipse((200 + step, 200, 260 + step, 500), outline=0, width=12)
    assert picture_text._understand(page, words).kind == DRAWING
    assert picture_text._understand(Image.new("L", (400, 200), 255), []).kind == DRAWING


# --------------------------------------------------------------------------- #
# Finding and opening pictures
# --------------------------------------------------------------------------- #
def test_the_part_cropped_away_in_word_is_never_shown():
    image = Image.new("RGB", (200, 100), "white")
    image.paste("red", (0, 0, 100, 100))                             # cut off by the author
    out = io.BytesIO()
    image.save(out, "PNG")
    doc = Document()
    shape = put(doc.add_paragraph(), out.getvalue())
    fill = shape._inline.graphic.graphicData.pic.find(qn("pic:blipFill"))
    crop = OxmlElement("a:srcRect")
    crop.set("l", "50000")
    fill.find(qn("a:blip")).addnext(crop)
    content = saved(doc)

    picture, = all_pictures(content)
    assert picture.crop[0] == 0.5 and picture.key != Picture(out.getvalue()).key
    shown = Image.open(io.BytesIO(picture_as_png(content, picture.key)))
    assert shown.size == (100, 100) and shown.getcolors() == [(10000, (255, 255, 255))]
    assert picture_as_png(content, Picture(out.getvalue()).key) is None       # not by the whole's key


def test_only_pictures_a_reader_of_the_file_sees_are_found():
    doc = Document()
    put(doc.sections[0].header.paragraphs[0], LOGO)
    put(doc.add_paragraph("Kept"), DRAWN)
    gone = doc.add_paragraph("Deleted")
    put(gone, SECRET)
    wrapper = OxmlElement("w:del")
    run = gone._p.findall(qn("w:r"))[-1]
    run.addprevious(wrapper)
    wrapper.append(run)
    assert [p.content for p in all_pictures(saved(doc))] == [DRAWN]


def test_what_cannot_be_opened_safely_is_left_alone():
    huge = io.BytesIO()
    Image.new("1", (MAX_PIXELS // 1000 + 1, 1000)).save(huge, "PNG")
    windows_drawing = b"\xd7\xcd\xc6\x9a" + bytes(100)
    pictures = [Picture(huge.getvalue()), Picture(windows_drawing), Picture(png(size=(20, 20)))]
    for picture in pictures[:2]:
        try:
            open_picture(picture)
            raise AssertionError("opened")
        except ValueError:
            pass
    original = picture_text._recognise
    picture_text._recognise = lambda folder: (_ for _ in ()).throw(AssertionError("nothing to read"))
    try:
        found = read_pictures(pictures)
    finally:
        picture_text._recognise = original
    assert [t.kind for t in found.values()] == [UNOPENED, UNOPENED]           # the icon is left out


def test_without_a_text_reader_the_pictures_are_unread_and_nothing_fails():
    original = picture_text._recognise
    def broken(folder):
        raise RuntimeError("no reader")
    picture_text._recognise = broken
    try:
        found = read_pictures([Picture(DRAWN)])
    finally:
        picture_text._recognise = original
    assert [t.kind for t in found.values()] == [UNREAD]


# --------------------------------------------------------------------------- #
# In a deviation list
# --------------------------------------------------------------------------- #
def picture_list():
    doc = Document()
    table = doc.add_table(rows=5, cols=4)
    for c, text in enumerate(["S. N", "URS point", "Comment Glatt",
                              "Internal comment\nnot to be forwarded to the customer"]):
        table.cell(0, c).text = text
    table.cell(1, 0).text = "1"
    for r, (point, answer) in enumerate([("", "Our tank holds 400 litres (ar)"),
                                         ("The zones shall be shown in a plan.", ""),
                                         ("The pump shall be mounted outside.", "Ok, as in the plan"),
                                         ("The door shall have a window.", "Ok")], start=1):
        table.cell(r, 1).text, table.cell(r, 2).text = point, answer
    put(table.cell(1, 1), SCREENSHOT)
    put(table.cell(1, 3), SECRET)
    put(table.cell(2, 2), DRAWN)
    put(table.cell(3, 2), DRAWN)
    return saved(doc)


def test_a_screenshot_is_the_wording_and_a_drawing_goes_with_the_answer():
    with reading():
        result, store = ingest(picture_list())
    stored = list(pairs(store).values())
    first, plan, pump, door = [(p['requirement'], p['comments'][0]) for p in stored]

    assert first[0]['text'] == "1. | Mixing tank | The tank shall hold 300 litres of water."
    assert first[0]['from_picture'] and first[0]['pictures'] == [Picture(SCREENSHOT).key]
    assert first[1]['comment_text'] == "Our tank holds 400 litres" and 'pictures' not in first[1]

    assert plan[1]['comment_text'] == SEE_PICTURE                      # the drawing is the answer
    assert plan[1]['pictures'] == [Picture(DRAWN).key] and not plan[1]['from_picture']
    assert pump[1]['comment_text'] == "Ok, as in the plan" and pump[1]['pictures']
    assert 'pictures' not in door[0] and 'pictures' not in door[1]
    assert result['answers_without_wording'] == 0 and result['read_from_pictures'] == 1


def test_a_picture_among_the_internal_comments_is_never_stored():
    with reading():
        _, store = ingest(picture_list())
    assert "Margin" not in str(store.pairs) and Picture(SECRET).key not in str(store.pairs)


def test_an_unreadable_screenshot_leaves_its_answer_out_and_says_so():
    with reading({**SAYS, SCREENSHOT: PictureText(UNREAD)}):
        result, store = ingest(picture_list())
    assert result['answers_without_wording'] == 1 and result['unread_pictures'] == 1
    assert len(store.pairs) == 3


# --------------------------------------------------------------------------- #
# In an ordinary URS
# --------------------------------------------------------------------------- #
TYPED = "The equipment shall be cleaned in place with purified water after every batch."


def picture_urs():
    doc = Document()
    doc.add_paragraph("User Requirement Specification for a mixing line, issued for quotation.")
    commented = doc.add_paragraph(TYPED)
    put(doc.add_paragraph(), SCREENSHOT)
    comment = doc.add_comment(commented.runs, text="As in this table:", author="Asha", initials="A")
    put(comment, png("teal"))
    return saved(doc)


def test_a_screenshot_in_a_urs_is_read_where_it_stands_and_marked():
    says = {**SAYS, png("teal"): PictureText(TEXT, ["EN 1 | Safety of tanks"])}
    content = picture_urs()
    with reading(says):
        result, store = ingest(content)
    stored = pairs(store)
    read = next(p for text, p in stored.items() if "300 litres" in text)
    assert read['requirement']['pictures'] == [Picture(SCREENSHOT).key]
    typed = next(p for text, p in stored.items() if text in TYPED)
    assert read['requirement']['from_picture'] and 'pictures' not in typed['requirement']
    assert result['docx_bytes'] == content                             # the customer's file, untouched


def test_a_picture_in_a_word_comment_is_part_of_the_comment():
    says = {**SAYS, png("teal"): PictureText(TEXT, ["EN 1 | Safety of tanks"])}
    with reading(says):
        _, store = ingest(picture_urs())
        listed, _ = ingest(picture_urs(), mode="comments")
    comment = next(p['comments'][0] for text, p in pairs(store).items() if text in TYPED)
    assert comment['comment_text'] == "As in this table: EN 1 | Safety of tanks"
    assert comment['pictures'] == [Picture(png("teal")).key] and comment['from_picture']
    assert listed['commented_requirements'][0]['comments'][0]['from_picture'] is True


def test_a_picture_that_breaks_the_reader_does_not_stop_the_upload():
    original = DocumentPictures.read
    DocumentPictures.read = classmethod(lambda cls, content: 1 / 0)
    try:
        result, _ = ingest(picture_urs())
    finally:
        DocumentPictures.read = original
    assert result['extracted'] >= 1 and result['read_from_pictures'] == 0


# --------------------------------------------------------------------------- #
# On the pages
# --------------------------------------------------------------------------- #
def test_a_match_shows_the_pictures_of_the_document_it_came_from():
    def row(**values):
        return SimpleNamespace(**{'requirement_id': 1, 'layer': 'none', 'match_source': '-',
                                  'matched_requirement': '', 'matched_picture': None,
                                  'comment_picture': None, **values})

    class Repository:
        asked = None

        def get_pictures(self, wanted):
            self.asked = wanted
            return {("Old.docx", "Zones"): {
                'document_id': 40, 'pictures': [], 'from_picture': False,
                'comments': '{"comments": [{"comment_text": "(See the picture.)", "author": "Glatt",'
                            ' "comment_type": "vendor_response", "pictures": ["k"], "from_picture": false}]}'}}

    rows = [row(layer='historical', match_source="Old.docx", matched_requirement="Zones"),
            row(requirement_id=2, layer='master', match_source="Master DB (D1)")]
    requirements = [{'id': 1, 'pictures': ['own'], 'from_picture': True}, {'id': 2}]
    repository = Repository()
    add_match_pictures(rows, requirements, 7, repository)
    assert repository.asked == [("Old.docx", "Zones")]
    assert rows[0].requirement_picture == {'document_id': 7, 'keys': ['own'], 'read': True}
    assert rows[0].comment_picture == {'document_id': 40, 'keys': ['k'], 'read': False}
    assert rows[0].matched_picture is None and rows[1].requirement_picture is None

    repository.get_pictures = lambda wanted: 1 / 0                     # never stops a match
    add_match_pictures(rows, requirements, 7, repository)


def test_what_is_stored_keeps_the_pictures():
    import utils.postgres_vectorstore_gemini as store
    from utils.comment_format import extract_clean_comments
    inserted = []
    connection = SimpleNamespace(cursor=lambda: SimpleNamespace(close=lambda: None),
                                 commit=lambda: None, close=lambda: None)
    library = object.__new__(store.PostgresVectorStoreGemini)
    library.connection_params = {}
    library._existing_requirement_keys = lambda *_: set()
    library._embed_texts = lambda cur, texts: [[0.0] for _ in texts]
    originals = store.psycopg2.connect, store.execute_values
    store.psycopg2.connect = lambda **_: connection
    store.execute_values = lambda cur, sql, rows, **_: inserted.extend(rows)
    try:
        assert library.add_requirements_with_individual_comments([{
            'requirement': {'text': "The tank shall hold water.", 'pictures': ['a'], 'from_picture': True},
            'comments': [{'comment_text': "As drawn", 'author': "Glatt", 'comment_type': "response",
                          'pictures': ['b', 'c'], 'from_picture': False}]}], "File.docx")
    finally:
        store.psycopg2.connect, store.execute_values = originals
    metadata, comments = inserted[0][2].adapted, inserted[0][4]
    assert metadata['pictures'] == ['a'] and metadata['from_picture'] is True
    assert extract_clean_comments(comments) == [{'text': "As drawn", 'author': "Glatt",
        'type': "response", 'pictures': ['b', 'c'], 'from_picture': False}]


def test_a_text_without_pictures_has_no_reference():
    assert picture_ref(7, {'text': 'x'}) is None and picture_ref(None, {'pictures': ['k']}) is None


# --------------------------------------------------------------------------- #
# The real reader
# --------------------------------------------------------------------------- #
def test_windows_reads_a_line_of_text():
    if sys.platform != "win32":
        print("      (skipped: needs Windows)")
        return
    image = Image.new("RGB", (900, 60), "white")
    font = ImageFont.truetype("arial.ttf", 24)
    ImageDraw.Draw(image).text((10, 15), "The mixing tank shall hold 300 litres of water.",
                               fill="black", font=font)
    out = io.BytesIO()
    image.save(out, "PNG")
    try:
        with tempfile.TemporaryDirectory() as folder:
            picture_text._recognise(Path(folder))
    except RuntimeError as exc:
        print(f"      (skipped: {exc})")
        return
    picture = Picture(out.getvalue())
    assert read_pictures([picture])[picture.key].rows == [
        "The mixing tank shall hold 300 litres of water."]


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

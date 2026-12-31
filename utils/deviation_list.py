"""
Reading a Glatt deviation list (a "Comment list to Specification") from a Word file.

Such a file is not a URS with remarks in the margin. It is one table with a row per URS point:
the point's wording, and Glatt's answer in a column of its own. Read as an ordinary URS, the
answer would be stored as part of the requirement. So a file laid out like this is read here, row
by row, into requirements that each carry their answer. From then on it is a document like any
other: filed under its customer, and used first when that customer sends something new.

Three things about these files decide how they are read:

* **Some of it is not for the customer.** There can be a column of internal comments ("not to be
  forwarded to the customer") and a page of sales strategy. Only the requirement's column and the
  answer column are read; nothing else in the file is ever stored.
* **The wording may be in two languages**, the customer's and then English. The English is kept,
  because that is what other documents are matched in.
* **The wording may be a screenshot** of the customer's URS, and the answer a drawing. The text of a
  screenshot is used and marked as such; a drawing is kept with the answer (utils/document_pictures.py).
* **Some lists give only a clause number**, not the wording. An answer without its question cannot
  be matched to anything, so those rows are counted and left out.

No model is used, so the API can call this.
"""

import io
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.oxml.ns import qn
from lxml import etree

from utils.document_pictures import SEE_PICTURE, DocumentPictures, Reading
from utils.docx_responses import INTERNAL_HEADER, Cell, Grid, build_grid

MIN_ANSWERS = 3              # fewer answers than this is not a list of them
MIN_SHARE = 0.5              # of the file's text, that the answered tables must hold
MIN_LETTERS = 8              # wording shorter than this is a clause number or a stray word

_GLATT = re.compile(r"glatt", re.I)
# Columns that never hold the requirement's wording.
_NOT_WORDING = re.compile(r"^\W*(?:s\W*n\W*o?|sr\W*no|no|nr|page|seite|date|commented by)\W*$", re.I)
# A row numbered like a chapter ("7.1", "10.") and not like a requirement ("REQ-100").
_CHAPTER = re.compile(r"^\d+(?:\.\d+)*\.?$")
# The initials a reviewer signs an answer with: "Ok (ar)". Not an abbreviation such as "(PW)".
_INITIALS = re.compile(r"\s*\(((?=[^)]*[a-zäöüß])[A-Za-zÄÖÜäöüß]{2,3})\)\s*$")


@dataclass
class DeviationRow:
    requirement: str
    answer: Optional[str]            # None when Glatt has not answered it (yet)
    author: str = "Glatt"
    number: str = ""                 # the customer's own number for it
    section: str = ""                # the heading it stands under
    # The pictures in the wording and in the answer (see Reading.fields), empty when there are none.
    requirement_pictures: Dict[str, Any] = field(default_factory=dict)
    answer_pictures: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DeviationList:
    rows: List[DeviationRow] = field(default_factory=list)
    without_wording: int = 0         # answers whose requirement is given only by number

    @property
    def answered(self) -> int:
        return sum(1 for row in self.rows if row.answer)


# --------------------------------------------------------------------------- #
# Two languages in one cell
# --------------------------------------------------------------------------- #
_ENGLISH = frozenset("the and of to for with must shall should be is are in by on or from as not "
                     "according will has have that this it".split())
# The small words of the languages these files come in: Spanish, Portuguese, German, French, Italian.
_OTHER = frozenset("el la los las del de y en para con por un una debe deben se al que "
                   "o os da do dos das em com uma deve não e "
                   "der die das und mit für von ist muss zu den dem ein eine "
                   "le les des et pour du est une dans il di per della nel".split())
_ACCENTED = re.compile(r"[áàâãçéèêëíìîñóòôõúùûäöüß]", re.I)


def _englishness(text: str) -> int:
    score = 0
    for word in re.findall(r"[^\W\d_]+", text.lower()):
        if word in _ENGLISH:
            score += 1
        elif word in _OTHER or _ACCENTED.search(word):
            score -= 1
    return score


def english_part(paragraphs: Sequence[str]) -> List[str]:
    """
    The English half of a text written in another language and then in English; all of it when it
    is not clearly that. ``paragraphs`` includes the blank ones, which often separate the two.
    """
    scores = [_englishness(p) for p in paragraphs]
    best: Optional[Tuple[Tuple[int, int], int]] = None
    for cut in range(1, len(paragraphs)):
        before, after = sum(scores[:cut]), sum(scores[cut:])
        if before <= -2 and after >= 1:
            # The cleanest cut, leaning towards one at a blank line; between equals, the later.
            rank = (after - before + (0 if paragraphs[cut - 1].strip() else 3), cut)
            if best is None or rank > best[0]:
                best = (rank, cut)
    return list(paragraphs[best[1]:] if best else paragraphs)


# --------------------------------------------------------------------------- #
# Reading the table
# --------------------------------------------------------------------------- #
def _paragraphs(tc) -> List[str]:
    """A cell's paragraphs, blank ones included; a line break inside one starts another."""
    lines: List[str] = []
    for p in tc.iter(qn("w:p")):
        parts = []
        for node in p.iter(qn("w:t"), qn("w:br"), qn("w:tab")):
            parts.append(node.text or "" if node.tag == qn("w:t")
                         else "\n" if node.tag == qn("w:br") else " ")
        lines.extend(re.sub(r"\s+", " ", line).strip() for line in "".join(parts).split("\n"))
    return lines


def _joined(lines: Sequence[str]) -> str:
    return " ".join(line for line in lines if line).strip()


def _letters(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


def _at(row: Sequence[Cell], column: int) -> Optional[Cell]:
    return next((c for c in row if c.start <= column < c.start + c.span), None)


def _answer(lines: Sequence[str]) -> Tuple[Optional[str], str]:
    """What Glatt says to the customer and who said it; ``None`` for a blank or a dash."""
    signed: List[str] = []
    kept = []
    for line in lines:
        found = _INITIALS.search(line)
        if found:
            signed.append(found.group(1))
            line = line[:found.start()].rstrip()
        kept.append(line)
    text = _joined(kept)
    author = f"Glatt ({', '.join(dict.fromkeys(signed))})" if signed else "Glatt"
    return (text if re.search(r"\w", text) else None), author


def _header(grid: Grid) -> Optional[Tuple[int, int]]:
    """(header row, answer column), when the table has a column for Glatt's answers."""
    if grid.answer is None or not _GLATT.search(grid.answer[1]):
        return None
    column = grid.answer[0]
    for index, row in enumerate(grid.rows[:3]):
        cell = _at(row, column)
        if cell is not None and _GLATT.search(_joined(_paragraphs(cell.tc))):
            return index, column
    return None


class _Cells:
    """Reads cells, with the text of the pictures in them."""

    def __init__(self, pictures: DocumentPictures, part):
        self._pictures, self._part = pictures, part

    def pictures(self, cell: Cell) -> Reading:
        return self._pictures.inside(cell.tc, self._part)

    def lines(self, cell: Cell) -> List[str]:
        """What is typed in the cell, then what its pictures say."""
        return _paragraphs(cell.tc) + self.pictures(cell).lines


def _wording_column(cells: _Cells, grid: Grid, header_row: int, answer: int) -> Optional[int]:
    """The column left of the answers that holds the most text: the requirement's wording."""
    best: Optional[Tuple[int, int]] = None
    for head in grid.rows[header_row]:
        name = _joined(_paragraphs(head.tc))
        if head.start >= answer or INTERNAL_HEADER.search(name) or _NOT_WORDING.match(name):
            continue
        size = sum(_letters(_joined(cells.lines(cell))) for row in grid.rows[header_row + 1:]
                   for cell in [_at(row, head.start)] if cell is not None)
        if best is None or size > best[0]:
            best = (size, head.start)
    return best[1] if best else None


def _read_table(cells: _Cells, grid: Grid, header_row: int, answer_column: int,
                out: DeviationList) -> None:
    wording_column = _wording_column(cells, grid, header_row, answer_column)
    section = ""
    for row in grid.rows[header_row + 1:]:
        answer_cell = _at(row, answer_column)
        wording_cell = _at(row, wording_column) if wording_column is not None else None
        if answer_cell is None or answer_cell is wording_cell:
            continue                                        # a title merged across the table
        answer, author = _answer(cells.lines(answer_cell))
        answer_pictures = cells.pictures(answer_cell).fields()
        if answer is None and answer_pictures:
            answer = SEE_PICTURE
        wording = _joined(english_part(cells.lines(wording_cell))) if wording_cell else ""
        wording_pictures = cells.pictures(wording_cell).fields() if wording_cell else {}
        number = next((text for cell in row if cell.start < (wording_column or 0)
                       for text in [_joined(_paragraphs(cell.tc))] if text), "")
        # Typed again in front of the wording. A number inside a picture is the picture's own.
        typed = _joined(_paragraphs(wording_cell.tc)) if wording_cell else ""
        if number and wording.startswith(number) and _letters(typed):
            wording = wording[len(number):].strip(" :-–")

        if answer is None and (_CHAPTER.match(number) or not wording):
            section = f"{number} {wording}".strip() or section
            continue                                        # a heading, or an empty row
        if _letters(wording) < MIN_LETTERS:
            out.without_wording += 1 if answer else 0
            continue
        out.rows.append(DeviationRow(wording, answer, author, number, section,
                                     wording_pictures, answer_pictures))


def read_deviation_list(docx_bytes: bytes,
                        pictures: Optional[DocumentPictures] = None) -> Optional[DeviationList]:
    """
    The rows of a deviation list, or None when the file is not one.

    It is one when most of its text is in tables with a filled-in column for Glatt's answers. A
    URS that merely has such a column in one table is left to the ordinary reader, which would
    otherwise lose everything outside that table. ``pictures`` is what the file's pictures say.
    """
    document = Document(io.BytesIO(docx_bytes))
    body = document.element.body
    cells = _Cells(pictures or DocumentPictures(), document.part)
    found = DeviationList()
    inside = 0
    for tbl in body.iter(qn("w:tbl")):
        grid = build_grid(tbl)
        header = _header(grid)
        if header is None:
            continue
        _read_table(cells, grid, *header, found)
        inside += sum(_letters(t.text or "") for t in tbl.iter(qn("w:t")))
    total = sum(_letters(t.text or "") for t in body.iter(qn("w:t")))
    if found.answered + found.without_wording < MIN_ANSWERS or inside < MIN_SHARE * total:
        return None
    return found


# --------------------------------------------------------------------------- #
# Whose it is
# --------------------------------------------------------------------------- #
_CUSTOMER_LABEL = re.compile(r"^\W*(?:customer|client)(?:\s*name|\s*'?s\s*name)?\s*:?\s*$", re.I)
_CUSTOMER_LINE = re.compile(r"^\W*(?:customer|client)\s*(?:name)?\s*:\s*(\S.*)$", re.I)
# What follows the name: a site, a unit, an address.
_AFTER_NAME = re.compile(r"\s+[-–—]\s*|\s*[–—]\s+|\s*[,;(/|]\s*")
_MAX_PART_BYTES = 20 * 1024 * 1024
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)


def short_customer_name(value: str) -> str:
    """The name without the site after it: "Alpha - Unit 2, Pune" is "Alpha"."""
    return _AFTER_NAME.split(value.strip(), maxsplit=1)[0].strip()


def _labelled_customer(root) -> Optional[str]:
    for tr in root.iter(qn("w:tr")):
        cells = [_joined(_paragraphs(tc)) for tc in tr.findall(qn("w:tc"))]
        for label, value in zip(cells, cells[1:]):
            if _CUSTOMER_LABEL.match(label) and _letters(value) >= 2:
                return value
    for p in root.iter(qn("w:p")):
        found = _CUSTOMER_LINE.match("".join(t.text or "" for t in p.iter(qn("w:t"))))
        if found and _letters(found.group(1)) >= 2:
            return found.group(1)
    return None


def find_customer(source) -> Optional[str]:
    """
    The customer a Word file says it is for ("Customer name: ..." in its page header or its text),
    or None. ``source`` is a path or an open file. A suggestion for a person to confirm, so a file
    that cannot be read is simply one with nothing to suggest.
    """
    try:
        with zipfile.ZipFile(source) as archive:
            parts = {info.filename: info for info in archive.infolist()}
            headers = sorted(n for n in parts if re.fullmatch(r"word/header\d*\.xml", n))
            for name in [*headers, "word/document.xml"]:
                if name not in parts or parts[name].file_size > _MAX_PART_BYTES:
                    continue
                customer = _labelled_customer(etree.fromstring(archive.read(name), _PARSER))
                if customer:
                    return short_customer_name(customer) or None
    except Exception:  # noqa: BLE001 - see above
        return None
    return None


def as_pairs(found: DeviationList, structurer: Any, document_name: str) -> List[dict]:
    """The rows as the requirement/comment pairs the library stores."""
    pairs = []
    for row in found.rows:
        context = " ".join(part for part in (row.section, row.number) if part) or document_name
        requirement = {**structurer.requirement(row.requirement, context, len(pairs) + 1),
                       **row.requirement_pictures}
        comments = [{'comment_text': row.answer, 'author': row.author,
                     'comment_type': 'vendor_response', 'confidence': 1.0,
                     'source': 'deviation_list', **row.answer_pictures}] if row.answer else []
        pairs.append({'requirement': requirement, 'comments': comments})
    return pairs

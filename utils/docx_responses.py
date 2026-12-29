"""
Writing the reviewers' responses into the customer's own Word file.

A URS comes in two shapes, and a response goes where a person would put it:

* a table with a column for the supplier's answer ("Vendor Remarks", "Supplier Response"): the
  response is written into that column, in the row of the requirement;
* anything else (no table, or a table with no such column): the response is added as a Word
  comment on the requirement's text, which is how Glatt's reviewers already mark up a URS and
  what ``utils/extractors.get_docx_comments_with_text_mapping`` reads back.

The requirements were read from the file as text, and where each one sat was not kept, so each is
found again: matched ignoring punctuation and spacing, walking through the file in the order the
requirements were stored. A requirement that cannot be found is reported, never guessed.

Only python-docx and lxml are used, no model, so the API can call this.
"""

import io
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.oxml.ns import qn
from docx.table import _Cell
from docx.text.paragraph import Paragraph

STYLE_AUTO = "auto"            # a column where the table has one, otherwise a comment
STYLE_COMMENTS = "comments"    # always a Word comment
STYLES = (STYLE_AUTO, STYLE_COMMENTS)

DEFAULT_AUTHOR = "URS Response"

# A header names the column for the supplier's answer when it says who answers.
_VENDOR = re.compile(r"vendor|supplier|bidder|manufacturer|glatt|offered|seller", re.I)
# A column that only says "Remarks" is the answer column if nothing else in the table is.
_GENERIC = re.compile(r"remark|response|comment|deviation|compliance|reply", re.I)
# ...and it is not the customer's own column.
_CUSTOMER = re.compile(r"customer|purchaser|buyer|client|owner|\buser\b", re.I)
# A column for our own people ("Internal comment, not to be forwarded to the customer").
INTERNAL_HEADER = re.compile(r"\bintern|not to be forwarded", re.I)

_HEADER_ROWS = 3             # the header is among the first rows
_MAX_HEADER = 40             # characters: a header is a label, not a paragraph
_MIN_KEY = 12                # a paragraph shorter than this is too common to identify a requirement
_WINDOW = 200                # how far ahead of the last match the next requirement is looked for
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def key_of(text: Optional[str]) -> str:
    """What makes two spellings the same text: letters and digits only, ignoring case."""
    return _NON_WORD.sub("", text or "").casefold()


# --------------------------------------------------------------------------- #
# Reading the file's layout
# --------------------------------------------------------------------------- #
@dataclass
class Cell:
    tc: Any
    start: int                 # first grid column
    span: int                  # how many grid columns it covers
    continues_above: bool      # the lower part of a vertically merged cell


@dataclass
class Grid:
    rows: List[List[Cell]]
    answer: Optional[Tuple[int, str]] = None        # (grid column, its header)


@dataclass
class Unit:
    """One paragraph of the file, in reading order."""
    index: int
    p: Any
    text: str
    key: str
    grid: Optional[Grid] = None
    row: int = 0
    cell: Optional[Cell] = None


def _tc_text(tc) -> str:
    return " ".join("".join(t.text or "" for t in p.iter(qn("w:t"))) for p in tc.iter(qn("w:p"))).strip()


def build_grid(tbl) -> Grid:
    rows: List[List[Cell]] = []
    for tr in tbl.findall(qn("w:tr")):
        column = 0
        pr = tr.find(qn("w:trPr"))
        before = pr.find(qn("w:gridBefore")) if pr is not None else None
        if before is not None:
            column += int(before.get(qn("w:val")) or 0)
        cells = []
        for tc in tr.findall(qn("w:tc")):
            tc_pr = tc.find(qn("w:tcPr"))
            span_el = tc_pr.find(qn("w:gridSpan")) if tc_pr is not None else None
            merge = tc_pr.find(qn("w:vMerge")) if tc_pr is not None else None
            span = int(span_el.get(qn("w:val"))) if span_el is not None else 1
            continues = merge is not None and merge.get(qn("w:val")) != "restart"
            cells.append(Cell(tc, column, span, continues))
            column += span
        rows.append(cells)
    grid = Grid(rows)
    grid.answer = _find_answer_column(grid)
    return grid


def _find_answer_column(grid: Grid) -> Optional[Tuple[int, str]]:
    """
    The column the supplier answers in, or None when the table has no such column.

    A header is a short label, so a long cell that happens to mention a supplier is not one. A
    column that says who answers ("Vendor Remarks") is the answer column. One that only says
    "Remarks" or "Comments" is, if nothing else in the table is and it is still empty: a column
    already filled in is somebody's comments, not a place waiting for ours.
    """
    headers: List[Tuple[int, str, int]] = []
    for row_index, row in enumerate(grid.rows[:_HEADER_ROWS]):
        for cell in row:
            text = _tc_text(cell.tc)
            if (text and cell.span == 1 and len(text) <= _MAX_HEADER
                    and not INTERNAL_HEADER.search(text)):
                headers.append((cell.start, text, row_index))

    vendor = [h for h in headers if _VENDOR.search(h[1]) and _GENERIC.search(h[1])]
    vendor = vendor or [h for h in headers if _VENDOR.search(h[1])]
    if len(vendor) == 1:
        return vendor[0][:2]
    if vendor:
        return None                                             # two candidates: do not guess

    generic = [h for h in headers if _GENERIC.search(h[1]) and not _CUSTOMER.search(h[1])]
    if len(generic) != 1 or len(headers) < 2:
        return None
    column, text, row_index = generic[0]
    below = [cell for row in grid.rows[row_index + 1:] for cell in row
             if cell.start == column and cell.span == 1 and not cell.continues_above]
    empty = sum(1 for cell in below if not _tc_text(cell.tc))
    return (column, text) if len(below) >= 2 and empty >= 0.8 * len(below) else None


def build_units(doc) -> List[Unit]:
    grids: Dict[Any, Grid] = {}          # keyed by the table element itself: ids can be reused
    units: List[Unit] = []
    for p in doc.element.body.iter(qn("w:p")):
        text = "".join(t.text or "" for t in p.iter(qn("w:t")))
        if not text.strip():
            continue
        unit = Unit(len(units), p, text, key_of(text))
        tc = next(p.iterancestors(qn("w:tc")), None)
        if tc is not None:
            tr, tbl = tc.getparent(), tc.getparent().getparent()
            grid = grids.get(tbl)
            if grid is None:
                grid = grids[tbl] = build_grid(tbl)
            rows = tbl.findall(qn("w:tr"))
            unit.grid, unit.row = grid, rows.index(tr)
            unit.cell = next((c for c in grid.rows[unit.row] if c.tc is tc), None)
        units.append(unit)
    return units


# --------------------------------------------------------------------------- #
# Finding each requirement again
# --------------------------------------------------------------------------- #
def _table_rows(units: Sequence[Unit]) -> List[Tuple[Unit, List[str]]]:
    """Each table row's first paragraph, with the text of each of its cells."""
    rows: Dict[Tuple[int, int], Tuple[Unit, Dict[int, str]]] = {}
    for unit in units:
        if unit.grid is None or unit.cell is None:
            continue
        first, cells = rows.setdefault((id(unit.grid), unit.row), (unit, {}))
        cells[id(unit.cell)] = cells.get(id(unit.cell), "") + unit.key
    return [(first, list(cells.values())) for first, cells in rows.values()]


def _find_row(rows: Sequence[Tuple[Unit, List[str]]], wanted: str, position: int) -> Optional[Unit]:
    """
    A requirement read from a table row is that row's cells joined, not always in the order
    they sit in. It is that row when every cell's text is in it and together they make up most of it.
    """
    for first, cells in rows:
        if first.index < position - 1 or len(cells) < 2:
            continue
        if all(cell in wanted for cell in cells) and sum(map(len, cells)) >= 0.6 * len(wanted):
            return first
    return None


def locate(units: Sequence[Unit], requirements: Sequence[Dict[str, Any]]) -> Dict[int, Optional[Unit]]:
    """
    The paragraph each requirement starts at, or None.

    A paragraph is the requirement's when it contains the requirement's text, or is a
    stretch of it long enough to be telling (a requirement stored with its heading in front,
    or one that runs over several paragraphs, starts or ends with one paragraph).
    """
    found: Dict[int, Optional[Unit]] = {}
    position = 0
    rows = _table_rows(units)
    for requirement in requirements:
        wanted = key_of(requirement["text"])
        found[requirement["id"]] = None
        if not wanted:
            continue

        def search(begin: int, end: int) -> Optional[Unit]:
            best: Optional[Unit] = None
            for unit in units[begin:end]:
                if wanted in unit.key and (len(wanted) >= _MIN_KEY or wanted == unit.key):
                    return unit
                if len(unit.key) >= _MIN_KEY and unit.key in wanted and (
                        best is None or len(unit.key) > len(best.key)):
                    best = unit
            return best

        unit = (search(position, position + _WINDOW) or search(0, len(units))
                or _find_row(rows, wanted, position))
        if unit is not None:
            found[requirement["id"]] = unit
            position = max(position, unit.index + 1)
    return found


# --------------------------------------------------------------------------- #
# Deciding where each response goes
# --------------------------------------------------------------------------- #
@dataclass
class Placement:
    requirement_id: int
    kind: str                          # 'column', 'comment' or 'unplaced'
    text: str
    author: Optional[str]
    unit: Optional[Unit] = None
    target: Optional[Cell] = None      # the answer cell, for 'column'
    header: Optional[str] = None
    reason: str = ""


def _answer_cell(unit: Unit) -> Optional[Cell]:
    """The cell for the answer in this requirement's row, or in the next row if it is merged over."""
    grid, cell = unit.grid, unit.cell
    if grid is None or grid.answer is None or cell is None:
        return None
    column = grid.answer[0]
    if cell.start > column:
        return None                                    # the text is itself right of the answer column
    for row in grid.rows[unit.row:unit.row + 2]:
        for candidate in row:
            if candidate.start == column and candidate.span == 1 and not candidate.continues_above:
                return candidate
        if not (cell.start <= column < cell.start + cell.span and cell.span > 1):
            return None                                # not merged over it: only this row counts
    return None


def plan(units: Sequence[Unit], requirements: Sequence[Dict[str, Any]],
         responses: Dict[int, Dict[str, Any]], style: str = STYLE_AUTO) -> List[Placement]:
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}")
    where = locate(units, requirements)
    placements = []
    for requirement in requirements:
        response = responses.get(requirement["id"])
        if not response or not (response.get("text") or "").strip():
            continue
        text, author = response["text"].strip(), response.get("author")
        unit = where.get(requirement["id"])
        if unit is None:
            placements.append(Placement(requirement["id"], "unplaced", text, author,
                                        reason="Not found in the Word file."))
            continue
        target = _answer_cell(unit) if style == STYLE_AUTO else None
        if target is not None:
            placements.append(Placement(requirement["id"], "column", text, author, unit, target,
                                        unit.grid.answer[1]))
        elif not Paragraph(unit.p, None).runs:
            placements.append(Placement(requirement["id"], "unplaced", text, author, unit,
                                        reason="Its text cannot be commented on."))
        else:
            placements.append(Placement(requirement["id"], "comment", text, author, unit))
    return placements


def summarise(placements: Sequence[Placement], already_there: int = 0) -> Dict[str, Any]:
    columns = sorted({p.header for p in placements if p.kind == "column" and p.header})
    return {
        "responses": len(placements),
        "in_column": sum(1 for p in placements if p.kind == "column") - already_there,
        "columns": columns,
        "as_comments": sum(1 for p in placements if p.kind == "comment"),
        "already_there": already_there,
        "unplaced": [{"requirement_id": p.requirement_id, "reason": p.reason}
                     for p in placements if p.kind == "unplaced"],
    }


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def _initials(author: str) -> str:
    return "".join(word[0] for word in re.findall(r"\w+", author))[:3].upper() or "UR"


def _write_into_cell(doc_cell: Cell, text: str, model: Optional[Paragraph]) -> bool:
    """Put the response in the cell; False if it is already there."""
    cell = _Cell(doc_cell.tc, None)
    if any(key_of(paragraph.text) == key_of(text) for paragraph in cell.paragraphs):
        return False
    first = cell.paragraphs[0]
    paragraph = first if len(cell.paragraphs) == 1 and not first.text.strip() else cell.add_paragraph()
    run = paragraph.add_run(text)
    if model is not None and model.runs:
        run.font.name, run.font.size = model.runs[0].font.name, model.runs[0].font.size
    return True


def apply(doc, placements: Sequence[Placement]) -> int:
    """Write the placements into ``doc``. Returns how many were already in their cell."""
    already_there = 0
    for placement in placements:
        if placement.kind == "column":
            model = Paragraph(placement.unit.p, None)
            if not _write_into_cell(placement.target, placement.text, model):
                already_there += 1
        elif placement.kind == "comment":
            runs = Paragraph(placement.unit.p, None).runs
            author = placement.author or DEFAULT_AUTHOR
            doc.add_comment(runs=[runs[0], runs[-1]], text=placement.text, author=author,
                            initials=_initials(author))
    return already_there


def _load(docx_bytes: bytes):
    doc = Document(io.BytesIO(docx_bytes))
    return doc, build_units(doc)


def preview(docx_bytes: bytes, requirements: Sequence[Dict[str, Any]],
            responses: Dict[int, Dict[str, Any]], style: str = STYLE_AUTO) -> Dict[str, Any]:
    """What a download would do, without making it."""
    _, units = _load(docx_bytes)
    placements = plan(units, requirements, responses, style)
    return summarise(placements, _count_already_there(placements))


def _count_already_there(placements: Sequence[Placement]) -> int:
    return sum(1 for p in placements if p.kind == "column" and any(
        key_of(paragraph.text) == key_of(p.text) for paragraph in _Cell(p.target.tc, None).paragraphs))


def export(docx_bytes: bytes, requirements: Sequence[Dict[str, Any]],
           responses: Dict[int, Dict[str, Any]], style: str = STYLE_AUTO) -> Tuple[bytes, Dict[str, Any]]:
    """The Word file with the responses written into it, and what was done."""
    doc, units = _load(docx_bytes)
    placements = plan(units, requirements, responses, style)
    already_there = apply(doc, placements)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue(), summarise(placements, already_there)

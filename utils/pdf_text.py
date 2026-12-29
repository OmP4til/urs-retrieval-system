"""
Read a PDF that already contains its text, and the comments written on it.

A PDF saved or printed from Word holds the words themselves, so they can be read exactly and in
seconds. Only a scan (pictures of pages) needs the OCR model, which wants about 7 GB of memory and
minutes per page. ``read_pdf`` returns None for a PDF that must go to the OCR model instead.

The text has the layout the requirement structurer expects from a Word file: one line per
paragraph, table cells joined with " | ".

PyMuPDF only. No model is loaded here.
"""
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# A page with fewer characters than this has no usable text of its own.
MIN_PAGE_CHARS = 40
# A picture covering this much of a page is a scan, even when a scanner added hidden text behind it.
SCAN_COVERAGE = 0.7
# Up to this much is a logo, which says nothing about the rest of the page.
LOGO_COVERAGE = 0.1
# More unreadable characters than this and the PDF's fonts do not say which letters they draw.
MAX_UNREADABLE = 0.05
# A line that is on this share of the pages is a page header or footer.
FURNITURE_SHARE = 0.6
FURNITURE_MIN_PAGES = 3
# As in the comment pairing: a shorter piece of text cannot say by itself where it belongs.
MIN_ANCHOR_CHARS = 15

# Word's bullets come out of a PDF as characters from the Symbol and Wingdings fonts.
_SYMBOL_BULLETS = re.compile('[\uf0a7\uf0b7\uf0d8\uf0fc\uf076\uf02d\u25aa\u25cf\u25e6\u2023\u2043]')
_BULLET = re.compile(r'^(?:[•·*]|[-–]\s|o\s(?=[A-Z]))\s*')
_HEADING = re.compile(r'^\d+(?:\.\d+)*[.)]?\s+[A-Z][^.]{2,80}$')
_CONTENTS_LINE = re.compile(r'\.{4,}\s*\d*\s*$')


@dataclass
class PdfContent:
    text: str
    # The text a comment was written against -> the comments, as read from a Word file.
    comments: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)


@dataclass
class _Segment:
    """One paragraph or table row, and where on which pages it is."""
    cells: List[str]
    boxes: List[Tuple[int, Any]]
    is_row: bool = False

    @property
    def text(self) -> str:
        return ' | '.join(c for c in self.cells if c)


@dataclass
class _Line:
    text: str
    box: Any


def _tidy(text: Optional[str]) -> str:
    return re.sub(r'\s+', ' ', _SYMBOL_BULLETS.sub('•', text or '')).strip()


def _letters(text: str) -> str:
    """Letters and digits only, as the comment pairing compares text."""
    return re.sub(r'[^a-z0-9]+', '', text.lower())


# --------------------------------------------------------------------------- #
# Scan or text?
# --------------------------------------------------------------------------- #
def _picture_share(page) -> float:
    area = abs(page.rect) or 1
    return max((abs(page.rect & info['bbox']) / area for info in page.get_image_info()), default=0.0)


def _has_own_text(doc) -> bool:
    """
    True when every page that shows something can be read without OCR. One scanned page is enough
    to say no: reading only the others would silently lose what is on it.
    """
    total = unreadable = 0
    for page in doc:
        text = _SYMBOL_BULLETS.sub('', page.get_text())
        shown = re.sub(r'\s', '', text)
        pictured = _picture_share(page)
        if pictured >= SCAN_COVERAGE:
            return False
        if len(shown) < MIN_PAGE_CHARS and (pictured > LOGO_COVERAGE or len(page.get_drawings()) > 20):
            return False                # hardly a word, but a picture or letters drawn as shapes
        total += len(shown)
        unreadable += sum(1 for c in shown if c == '\ufffd' or '\ue000' <= c <= '\uf8ff' or ord(c) < 32)
    return total > 0 and unreadable / total <= MAX_UNREADABLE


def _open(path):
    import fitz
    try:
        doc = fitz.open(str(path))
    except Exception as exc:  # noqa: BLE001 - whatever is wrong with it, the OCR path reports it
        logger.info("Could not read %s directly: %s", Path(path).name, exc)
        return None
    if doc.needs_pass or not doc.page_count:
        doc.close()
        return None
    return doc


def needs_ocr(path) -> bool:
    """True when the PDF is a scan, or cannot be read directly for any other reason."""
    doc = _open(path)
    if doc is None:
        return True
    with doc:
        return not _has_own_text(doc)


# --------------------------------------------------------------------------- #
# Lines, paragraphs and table rows
# --------------------------------------------------------------------------- #
def _visual_lines(page, outside) -> List[_Line]:
    """The page's lines from top to bottom, without those inside the ``outside`` boxes."""
    import fitz
    pieces = []
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', ()):
            text = ''.join(span['text'] for span in line['spans'])
            box = fitz.Rect(line['bbox'])
            middle = (box.tl + box.br) / 2
            if text.strip() and not any(middle in table for table in outside):
                pieces.append((box, text))
    pieces.sort(key=lambda p: (p[0].y0, p[0].x0))

    # "8.2" and "PROCESS REQUIREMENTS" are separate pieces that stand on one line.
    rows: List[List[Tuple[Any, str]]] = []
    for box, text in pieces:
        if rows:
            last = rows[-1][-1][0]
            shared = min(last.y1, box.y1) - max(last.y0, box.y0)
            if shared > 0.6 * min(last.height, box.height):
                rows[-1].append((box, text))
                continue
        rows.append([(box, text)])

    lines = []
    for row in rows:
        row.sort(key=lambda p: p[0].x0)
        whole = fitz.Rect(row[0][0])
        for box, _ in row[1:]:
            whole |= box
        lines.append(_Line(_tidy(' '.join(text for _, text in row)), whole))
    return lines


def _paragraphs(lines: List[_Line], page_no: int) -> List[_Segment]:
    """Join wrapped lines. A gap, a bullet or a numbered heading starts something new."""
    out: List[_Segment] = []
    previous: Optional[_Line] = None
    after_heading = False
    for line in lines:
        gap = previous is not None and line.box.y0 - previous.box.y1 > 0.9 * line.box.height
        ended = previous is None or after_heading or gap or previous.text[-1] in '.:;'
        heading = bool(_HEADING.match(line.text)) and ended
        lone_bullet = previous is not None and previous.text == '•'
        new = previous is None or after_heading or heading or (
            not lone_bullet and (gap or bool(_BULLET.match(line.text))))
        if new:
            out.append(_Segment([line.text], [(page_no, line.box)]))
        else:
            out[-1].cells[0] += ' ' + line.text
            out[-1].boxes.append((page_no, line.box))
        previous, after_heading = line, heading
    return out


def _table_rows(table, page_no: int) -> List[_Segment]:
    import fitz
    rows = []
    for cells, row in zip(table.extract(), table.rows):
        texts = [_tidy(c) for c in cells]
        if any(texts):
            rows.append(_Segment(texts, [(page_no, fitz.Rect(row.bbox))], is_row=True))
    return rows


def _furniture_key(text: str) -> str:
    return re.sub(r'\d+', '#', text.lower())


def _read_segments(doc) -> List[_Segment]:
    import fitz
    pages: List[List[_Segment]] = []
    for page_no, page in enumerate(doc):
        tables = [t for t in page.find_tables().tables if t.row_count and t.col_count > 1]
        parts = _paragraphs(_visual_lines(page, [fitz.Rect(t.bbox) for t in tables]), page_no)
        for table in tables:
            parts.extend(_table_rows(table, page_no))
        parts.sort(key=lambda s: (s.boxes[0][1].y0, s.boxes[0][1].x0))
        pages.append(parts)

    # What stands at the same height on most pages is a header or a footer, not content. The
    # height matters: a repeated column title ("URS ID | Requirements") moves about.
    seen = Counter(key for parts in pages for key in {_place(s) for s in parts})
    limit = max(FURNITURE_MIN_PAGES, FURNITURE_SHARE * len(pages))
    furniture = {key for key, count in seen.items() if count >= limit}

    out: List[_Segment] = []
    header: Optional[List[str]] = None
    for page_no, parts in enumerate(pages):
        content = [s for s in parts if _place(s) not in furniture and not _CONTENTS_LINE.search(s.text)]
        at_top = True
        for segment in content:
            last = out[-1] if out else None
            continues = at_top and last is not None and last.is_row and segment.is_row \
                and len(last.cells) == len(segment.cells)
            if continues and segment.cells == header:
                continue                                    # the column titles, printed again
            if continues and not segment.cells[0]:
                # A row cut in two by the end of the page: put it back together.
                last.cells = [_tidy(f'{a} {b}') for a, b in zip(last.cells, segment.cells)]
                last.boxes.extend(segment.boxes)
                at_top = False
                continue
            if segment.is_row and (last is None or not last.is_row or at_top):
                header = segment.cells
            out.append(segment)
            at_top = False
    return out


def _place(segment: _Segment) -> Tuple[str, int]:
    return _furniture_key(segment.text), round(segment.boxes[0][1].y0 / 10)


# --------------------------------------------------------------------------- #
# Comments
# --------------------------------------------------------------------------- #
def _marked(page, annot) -> Tuple[str, List[Any]]:
    """The words a highlight (or underline, or strike-out) covers, and the boxes of those words."""
    import fitz
    corners = annot.vertices or []
    quads = [fitz.Quad(corners[i:i + 4]).rect for i in range(0, len(corners) - 3, 4)]
    words = [(fitz.Rect(w[:4]), w[4]) for w in page.get_text('words')]
    covered = [(box, word) for box, word in words
               if any((box.tl + box.br) / 2 in quad for quad in quads)]
    return _tidy(' '.join(word for _, word in covered)), [box for box, _ in covered]


def _anchors(marked: str, boxes: List[Any], page_no: int, segments: List[_Segment]) -> List[str]:
    """
    The text a comment belongs to. The marked words themselves, when they are long enough and occur
    once; otherwise the whole paragraphs or rows they stand in, which their position on the page
    says for certain. Never a guess from similar wording.
    """
    letters = _letters(marked)
    if len(letters) >= MIN_ANCHOR_CHARS and sum(letters in _letters(s.text) for s in segments) == 1:
        return [marked]
    return [s.text for s in segments
            if any(no == page_no and (word.tl + word.br) / 2 in box for no, box in s.boxes for word in boxes)]


def _read_comments(doc, segments: List[_Segment]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    unplaced = 0
    for page_no, page in enumerate(doc):
        notes = list(page.annots() or ())
        found = {}
        for note in notes:
            if note.vertices and note.type[1] in ('Highlight', 'Underline', 'Squiggly', 'StrikeOut'):
                found[note.xref] = _anchors(*_marked(page, note), page_no, segments)
        for note in notes:
            text = _tidy(note.info.get('content'))
            if not text:
                continue
            # A reply has no place of its own; it belongs where the comment it answers does.
            anchors = found.get(note.xref) or found.get(note.irt_xref) or []
            unplaced += not anchors
            for anchor in anchors:
                out.setdefault(anchor, []).append(
                    {'id': str(note.xref), 'text': text, 'author': _tidy(note.info.get('title')) or None})
    if unplaced:
        logger.info("%d comment(s) in the PDF are not attached to any text and were left out", unplaced)
    return out


def read_pdf(path) -> Optional[PdfContent]:
    """The PDF's text and comments, or None when it needs the OCR model."""
    doc = _open(path)
    if doc is None:
        return None
    with doc:
        if not _has_own_text(doc):
            return None
        segments = _read_segments(doc)
        text = '\n\n'.join(s.text for s in segments)
        comments = _read_comments(doc, segments)
        logger.info("Read %d page(s) of %s directly: %d characters, comments on %d place(s)",
                    doc.page_count, Path(path).name, len(text), len(comments))
        return PdfContent(text, comments)

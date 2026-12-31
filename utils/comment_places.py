"""
Which requirement a Word comment is on, from where it stands in the file.

Word records the exact stretch of the document a comment was written on, and the requirements are
read from the same document. So each requirement is found again in the document, and a comment
belongs to the requirements its stretch touches.

Comparing wording alone cannot do this. "STS in rpm" is too short to look for; five tables can have
the row "Operating pressure required", and the answer for steam then lands on all five; a comment on
a whole cell is not worded like the requirement made of its row.

* A comment on a line that was not taken for a requirement ("Pan motor speed | STS in rpm", or a
  heading such as "Training:") makes it one: somebody answered it, so it is a point to answer.
* What the place cannot settle is left out and reported, never guessed: a requirement whose words
  stand in several places, or a comment on a word or two with nothing around them.

Only lxml is used, no model.
"""

import io
import logging
import re
import zipfile
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from docx.oxml.ns import qn
from lxml import etree

logger = logging.getLogger(__name__)

MIN_LETTERS = 8              # a line with fewer says nothing without what is around it
MAX_LABEL = 80               # a longer cell in front of a line is text of its own, not its label
SHORT = 40                   # a line at least this long says what it is about by itself
_CLEAR_OVERLAP = 15          # letters: a stretch often ends a word or two into the next sentence
_CLAUSE = re.compile(r"\d+(?:\.\d+)+\s")
_POINT = re.compile(r"^(?:[-•·\s]+|\d{1,3}[.)]\s+)")
_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)

Span = Tuple[int, int]


def plain(text: str) -> str:
    """Lower case letters and digits only: Word splits words into pieces at any point."""
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _text(p) -> str:
    """A paragraph's own text, without that of a text box inside it."""
    parts = [node.text or "" if node.tag == qn("w:t") else " "
             for node in p.iter(qn("w:t"), qn("w:tab"), qn("w:br"))
             if next(node.iterancestors(qn("w:p"))) is p]
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _touches(a: Span, b: Span) -> bool:
    overlap = min(a[1], b[1]) - max(a[0], b[0])
    shorter = min(a[1] - a[0], b[1] - b[0])
    return overlap > 0 and (overlap >= _CLEAR_OVERLAP or 2 * overlap >= shorter)


@dataclass
class Places:
    """The document's text as one string of letters and digits, and what stands where in it."""
    text: str = ""
    paragraphs: List[Any] = field(default_factory=list)
    starts: List[int] = field(default_factory=list)                      # of each paragraph
    rows: Dict[Any, Span] = field(default_factory=dict)                  # a table row's stretch
    comments: Dict[str, Span] = field(default_factory=dict)              # a comment's stretch
    records: Dict[str, Dict[str, Any]] = field(default_factory=dict)     # every comment's own words

    def find(self, text: str) -> List[Span]:
        """Everywhere this text stands, up to two places: more says nothing more."""
        key, found = plain(text), []
        at = self.text.find(key) if key else -1
        while at >= 0 and len(found) < 2:
            found.append((at, at + len(key)))
            at = self.text.find(key, at + 1)
        return found

    def _paragraphs(self, span: Span) -> List[Any]:
        """The paragraphs a stretch touches, those with only a stray word of it left out."""
        found = []
        for i in range(max(bisect_right(self.starts, span[0]) - 1, 0), len(self.starts)):
            if self.starts[i] >= span[1]:
                break
            end = self.starts[i + 1] if i + 1 < len(self.starts) else len(self.text)
            if _touches((self.starts[i], end), span):
                found.append(self.paragraphs[i])
        return found

    def row_of(self, span: Span) -> Optional[Any]:
        """The one table row a stretch is in; None outside a table or over several rows."""
        rows = {_row(p) for p in self._paragraphs(span)}
        return rows.pop() if len(rows) == 1 else None

    def line_of(self, span: Span, label: bool = False) -> str:
        """
        The line a stretch is on, cells joined with " | ": the whole row when its cells hold one line
        each, else its own paragraphs, with ``label`` after the short cells in front of them
        ("3.3 | Equipment | Stirrer"), which say what a short line is about.
        """
        found = self._paragraphs(span)
        row = self.row_of(span)
        cells = _cells(row) if row is not None else {}
        if cells and _one_line_each(cells):
            return " | ".join(lines[0] for lines in cells.values() if lines)
        own = " ".join(filter(None, map(_text, found)))
        before: List[str] = []
        if label and cells and len(own) < SHORT:
            for cell, lines in cells.items():
                if cell is _cell(found[0]):
                    break
                before.extend([" ".join(lines)] if len(" ".join(lines)) <= MAX_LABEL else [])
        if _CLAUSE.match(own):
            before = []                                 # it has its own number: "5.4.3 Alarms"
        elif before:
            own = _POINT.sub("", own)
        return " | ".join(filter(None, [*before, own]))

    def lines(self) -> List[Span]:
        """The stretch of every line of the document: each simple row, and each other paragraph."""
        out: Dict[Span, None] = {}
        for i, p in enumerate(self.paragraphs):
            end = self.starts[i + 1] if i + 1 < len(self.starts) else len(self.text)
            row = _row(p)
            span = (self.rows[row] if row in self.rows and _one_line_each(_cells(row))
                    else (self.starts[i], end))
            if span[0] < span[1]:
                out[span] = None
        return list(out)


def _row(p) -> Optional[Any]:
    return next(p.iterancestors(qn("w:tr")), None)


def _cell(p) -> Optional[Any]:
    return next(p.iterancestors(qn("w:tc")), None)


def _cells(row) -> Dict[Any, List[str]]:
    """The lines in each cell of a row, without those of a table inside it."""
    cells: Dict[Any, List[str]] = {}
    for p in row.iter(qn("w:p")):
        if _row(p) is row:
            cells.setdefault(_cell(p), []).extend(filter(None, [_text(p)]))
    return cells


def _one_line_each(cells: Dict[Any, List[str]]) -> bool:
    return all(len(lines) <= 1 for lines in cells.values())


def read_places(docx_bytes: bytes) -> Places:
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as archive:
        body = etree.fromstring(archive.read("word/document.xml"), _PARSER).find(qn("w:body"))
        comments = (etree.fromstring(archive.read("word/comments.xml"), _PARSER)
                    if "word/comments.xml" in archive.namelist() else ())
    places = Places()
    for comment in comments:
        words = " ".join(filter(None, (_text(p) for p in comment.iter(qn("w:p")))))
        places.records[comment.get(qn("w:id"))] = {
            "id": comment.get(qn("w:id")), "text": words, "author": comment.get(qn("w:author"))}

    parts: List[str] = []
    size = 0
    opened: Dict[str, int] = {}
    referred: Dict[str, Any] = {}
    inside: Dict[Any, Span] = {}                                          # a paragraph's stretch
    for node in body.iter(qn("w:p"), qn("w:t"), qn("w:commentRangeStart"), qn("w:commentRangeEnd"),
                          qn("w:commentReference")):
        if next(node.iterancestors(_FALLBACK), None) is not None:
            continue                                    # a text box again, for old versions of Word
        if node.tag == qn("w:p"):
            places.paragraphs.append(node)
            places.starts.append(size)
        elif node.tag == qn("w:t"):
            start, piece = size, plain(node.text or "")
            parts.append(piece)
            size += len(piece)
            for up in node.iterancestors(qn("w:p"), qn("w:tr")):
                spans = inside if up.tag == qn("w:p") else places.rows
                spans[up] = (spans.get(up, (start, 0))[0], size)
        elif node.tag == qn("w:commentRangeStart"):
            opened[node.get(qn("w:id"))] = size
        elif node.tag == qn("w:commentRangeEnd"):
            start = opened.pop(node.get(qn("w:id")), size)
            if start < size:
                places.comments[node.get(qn("w:id"))] = (start, size)
        else:
            referred[node.get(qn("w:id"))] = next(node.iterancestors(qn("w:p")), None)
    # A comment put at a point, not on a stretch, is on the paragraph it is in.
    for cid, p in referred.items():
        if cid not in places.comments and p in inside:
            places.comments[cid] = inside[p]
    places.text = "".join(parts)
    return places


def _locate(places: Places, texts: Sequence[str], by_line: Dict[str, List[Span]]
            ) -> List[Optional[Span]]:
    """Where each requirement stands, or None when that is not one certain place."""
    out: List[Optional[Span]] = []
    for text in texts:
        found = places.find(text)
        if len(found) != 1:
            # Part of its row was left out ("Yes", "Display"), or its words also stand inside others.
            found = by_line.get(plain(text), [])
        out.append(found[0] if len(found) == 1 else None)
    return out


def _on_requirements(places: Places, span: Span, spans: Sequence[Optional[Span]]) -> List[int]:
    """The requirements (by index) a comment's stretch is on."""
    touched = [i for i, s in enumerate(spans) if s is not None and _touches(s, span)]
    row = places.row_of(span)
    if touched or row is None or not _one_line_each(_cells(row)):
        return touched
    # A comment on the number or the label of a row is on the row, when that is one requirement.
    here = [i for i, s in enumerate(spans) if s is not None and _touches(s, places.rows[row])]
    return here if len(here) == 1 else []


def pair_comments(pairs: List[Dict[str, Any]], structured: Dict[str, List[Dict[str, Any]]],
                  places: Places, structurer: Any, document_name: str
                  ) -> Tuple[int, List[Dict[str, str]]]:
    """
    Attach each Word comment to the requirements it is on. ``pairs`` is changed in place, and gains
    a requirement for each commented line that was not one. ``structured`` is the comments by the
    words they are on, as ``extractors.get_docx_comments_with_text_mapping`` gives them.

    Returns how many comments were attached, and those that were not: ``{on, comment}``.
    """
    records = {**places.records,
               **{c.get("id"): c for comments in structured.values() for c in comments}}
    by_line: Dict[str, List[Span]] = defaultdict(list)
    labelled: Dict[str, int] = defaultdict(int)
    for span in places.lines():
        by_line[plain(structurer.line(places.line_of(span)))].append(span)
        labelled[plain(structurer.line(places.line_of(span, label=True)))] += 1
    texts = [pair["requirement"].get("text") or "" for pair in pairs]
    spans = _locate(places, texts, by_line)
    known = {plain(text) for text in texts}
    made: Dict[str, Tuple[Span, Dict[str, Any]]] = {}
    attached, left = 0, []

    for cid, record in sorted(records.items(), key=lambda r: places.comments.get(r[0], (0, 0))):
        words = (record.get("text") or "").strip()
        if not words:
            continue
        span = places.comments.get(cid)
        targets: List[Dict[str, Any]] = []
        on = ""
        if span is not None:
            on = places.line_of(span)
            targets = [pairs[i] for i in _on_requirements(places, span, spans)]
            line = structurer.line(places.line_of(span, label=True))
            key = plain(line)
            # The same line twice in the document is two points, and its wording cannot say which.
            if (not targets and sum(ch.isalpha() for ch in line) >= MIN_LETTERS
                    and key not in known and labelled[key] <= 1):
                if key not in made:
                    made[key] = span, {"requirement": structurer.requirement(line, document_name, 0),
                                       "comments": []}
                targets = [made[key][1]]
        if not targets:
            left.append({"on": on[:300], "comment": words[:1000]})
            continue
        attached += 1
        for pair in targets:
            if all(c["comment_text"] != words for c in pair["comments"]):
                pair["comments"].append({
                    "comment_text": words,
                    "author": (record.get("author") or "Unknown").strip(),
                    "comment_type": "docx_structured",
                    "confidence": 1.0,
                    "source": "docx_structured",
                    "match_method": "place",
                    "matched_to": on[:100],
                    **{name: record[name] for name in ("pictures", "from_picture") if name in record},
                })

    # Each new requirement goes where it stands, after the last one that starts before it.
    for span, pair in made.values():
        after = max((i for i, s in enumerate(spans) if s is not None and s[0] <= span[0]), default=-1)
        pairs.insert(after + 1, pair)
        spans.insert(after + 1, span)
    if left:
        logger.info("%d comment(s) could not be placed on a requirement", len(left))
    return attached, left

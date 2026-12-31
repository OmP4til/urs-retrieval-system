"""
Using what a Word file's pictures say, in the place each picture stands.

``utils/docx_pictures.py`` finds the pictures and ``utils/picture_text.py`` reads them. Here the
result goes where it belongs:

* a picture of text in the document or a table cell is read as if it had been typed there;
* one inside a Word comment, or in Glatt's answer, becomes part of that comment, a drawing included:
  its text is not used, but the comment keeps a reference to it so it can be shown;
* everything that came from a picture says so (``from_picture``), because reading a picture can go
  wrong and a person has to be able to check it against the original.
"""

import io
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from utils.docx_pictures import all_pictures, comment_pictures, pictures_in
from utils.picture_text import TEXT, UNOPENED, UNREAD, PictureText, read_pictures

SEE_PICTURE = "(See the picture.)"
_MIN_KEY = 15                # letters and digits two texts must share to be called the same


@dataclass
class Reading:
    """The pictures of one place: their text, and the ones that can be shown."""
    lines: List[str] = field(default_factory=list)
    keys: List[str] = field(default_factory=list)

    @property
    def has_text(self) -> bool:
        return bool(self.lines)

    def fields(self) -> Dict[str, Any]:
        """What a requirement or a comment remembers about its pictures; nothing when it has none."""
        return {"pictures": self.keys, "from_picture": self.has_text} if self.keys else {}


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


class DocumentPictures:
    def __init__(self, texts: Optional[Dict[str, PictureText]] = None):
        self.texts = texts or {}

    @classmethod
    def read(cls, docx_bytes: bytes) -> "DocumentPictures":
        pictures = all_pictures(docx_bytes)
        return cls(read_pictures(pictures) if pictures else {})

    @property
    def unread(self) -> int:
        return sum(1 for t in self.texts.values() if t.kind in (UNREAD, UNOPENED))

    @property
    def any_text(self) -> bool:
        return any(t.kind == TEXT for t in self.texts.values())

    def _of(self, pictures) -> Reading:
        reading = Reading()
        for picture in pictures:
            found = self.texts.get(picture.key)
            if found is None or found.kind == UNOPENED:
                continue                                    # an icon, or nothing that can be shown
            reading.keys.append(picture.key)
            if found.kind == TEXT and found.text:
                reading.lines.append(found.text)
        return reading

    def inside(self, element, part) -> Reading:
        """The pictures inside a paragraph or a table cell."""
        return self._of(pictures_in(element, part)) if self.texts else Reading()

    def typed_in(self, docx_bytes: bytes) -> bytes:
        """
        The Word file with each picture's text typed after the paragraph the picture is in, for the
        ordinary reader. Only for reading: the file that is kept is the customer's own.
        """
        if not self.any_text:
            return docx_bytes
        document = Document(io.BytesIO(docx_bytes))
        done = set()
        for p in list(document.element.body.iter(qn("w:p"))):
            if any(True for _ in p.iterancestors(qn("w:p"))):
                continue                                    # in a text box: read with its paragraph
            after = p
            for picture in pictures_in(p, document.part):
                found = self.texts.get(picture.key)
                if found is None or found.kind != TEXT or picture.key in done:
                    continue
                done.add(picture.key)
                for row in found.rows:
                    line, run, text = OxmlElement("w:p"), OxmlElement("w:r"), OxmlElement("w:t")
                    text.text = row
                    run.append(text)
                    line.append(run)
                    after.addnext(line)
                    after = line
        out = io.BytesIO()
        document.save(out)
        return out.getvalue()

    def add_to_comments(self, docx_bytes: bytes, structured: Dict[str, List[Dict[str, Any]]]
                        ) -> Dict[str, List[Dict[str, Any]]]:
        """The Word comments, each with the text of its pictures added and the pictures noted."""
        if not self.texts:
            return structured
        readings = {cid: self._of(found) for cid, found in comment_pictures(docx_bytes).items()}
        out = deepcopy(structured)
        for records in out.values():
            for record in records:
                reading = readings.get(record.get("id"))
                if reading is None or not reading.keys:
                    continue
                typed = (record.get("text") or "").strip()
                record["text"] = " ".join(filter(None, [typed, *reading.lines])) or SEE_PICTURE
                record.update(reading.fields())
        return out

    def mark(self, requirements: List[Dict[str, Any]]) -> None:
        """Note on each requirement the picture its text was read from, if it was."""
        rows = [(key, _key(row)) for key, found in self.texts.items() if found.kind == TEXT
                for row in found.rows]
        for requirement in requirements:
            text = _key(requirement.get("text") or "")
            if len(text) < _MIN_KEY and not any(text == row for _, row in rows):
                continue
            keys = [key for key, row in rows
                    if row and (text in row or (len(row) >= _MIN_KEY and row in text))]
            if keys:
                requirement.update(pictures=list(dict.fromkeys(keys)), from_picture=True)

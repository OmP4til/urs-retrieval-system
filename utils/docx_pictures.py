"""
The pictures in a Word file: which cell, paragraph or comment each is in, and how to show one again.

A picture is known by its ``key``, a fingerprint of its content. Only the key is stored with a
requirement; the picture itself stays in the original Word file, which is kept anyway, and is taken
out of it when somebody looks. So there is one copy, and a key can never show a different picture
than the one that was read, even after the file is uploaded again.

A picture cropped in Word still contains the parts that were cut away, which its author may not
have meant to send. The crop is applied before a picture is read or shown.

Page headers are not looked at: what is in them is a logo. Only python-docx, lxml and Pillow are
used, no model, so the API can call this.
"""

import hashlib
import io
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml.ns import qn
from lxml import etree
from PIL import Image

KEY_PATTERN = r"^[0-9a-f]{32}$"
MAX_PIXELS = 60_000_000    # a larger picture is not opened (a small file can unpack to gigabytes)
MAX_SHOWN_SIDE = 3000
# Windows drawings (WMF, EMF) are left out on purpose: opening one runs its drawing commands.
_FORMATS = ("PNG", "JPEG", "GIF", "BMP", "TIFF", "WEBP")

_IMAGEDATA = "{urn:schemas-microsoft-com:vml}imagedata"
# A second copy of a picture for old versions of Word, and text that was deleted or moved away.
_NOT_SHOWN = {"{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback",
              qn("w:del"), qn("w:moveFrom")}
_PARSER = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False)

Crop = Tuple[float, float, float, float]          # share cut off the left, top, right and bottom


@dataclass(frozen=True)
class Picture:
    content: bytes
    crop: Crop = (0.0, 0.0, 0.0, 0.0)

    @property
    def key(self) -> str:
        return hashlib.sha256(self.content + repr(self.crop).encode()).hexdigest()[:32]


# --------------------------------------------------------------------------- #
# Finding them
# --------------------------------------------------------------------------- #
def _share(value: Optional[str]) -> float:
    """A VML crop: "6554f" (of 65536), "10%" or "0.1"."""
    found = re.fullmatch(r"(-?[\d.]+)(f|%)?", value or "")
    try:
        number = float(found.group(1)) if found else 0.0
    except ValueError:
        return 0.0
    return number / {"f": 65536, "%": 100, None: 1}[found.group(2)] if found else 0.0


def _crop(element) -> Crop:
    if element.tag == _IMAGEDATA:
        sides = [_share(element.get(name)) for name in ("cropleft", "croptop", "cropright", "cropbottom")]
    else:
        rect = element.getparent().find(qn("a:srcRect"))
        sides = [int(rect.get(side) or 0) / 100_000 if rect is not None else 0.0 for side in "ltrb"]
    left, top, right, bottom = (round(min(max(side, 0.0), 1.0), 5) for side in sides)
    return left, top, right, bottom


def pictures_in(element, part) -> List[Picture]:
    """The pictures inside ``element`` of a document part, in reading order, each once."""
    found: Dict[str, Picture] = {}
    for node in element.iter(qn("a:blip"), _IMAGEDATA):
        if any(up.tag in _NOT_SHOWN for up in node.iterancestors()):
            continue
        relation = part.rels.get(node.get(qn("r:embed")) or node.get(qn("r:id")) or "")
        if relation is None or relation.is_external:
            continue
        picture = Picture(relation.target_part.blob, _crop(node))
        found.setdefault(picture.key, picture)
    return list(found.values())


def _comments(document) -> Iterable[Tuple[str, Any, Any]]:
    """(id, element, part) of every Word comment."""
    for relation in document.part.rels.values():
        if relation.reltype == RELATIONSHIP_TYPE.COMMENTS and not relation.is_external:
            part = relation.target_part
            for comment in etree.fromstring(part.blob, _PARSER).iter(qn("w:comment")):
                yield comment.get(qn("w:id")), comment, part


def comment_pictures(docx_bytes: bytes) -> Dict[str, List[Picture]]:
    """The pictures in each Word comment that has any, by the comment's id."""
    found = {cid: pictures_in(comment, part)
             for cid, comment, part in _comments(Document(io.BytesIO(docx_bytes)))}
    return {cid: pictures for cid, pictures in found.items() if pictures}


def all_pictures(docx_bytes: bytes) -> List[Picture]:
    """Every picture in the text and the comments, each once."""
    document = Document(io.BytesIO(docx_bytes))
    found = {p.key: p for p in pictures_in(document.element.body, document.part)}
    for _, comment, part in _comments(document):
        found.update((p.key, p) for p in pictures_in(comment, part))
    return list(found.values())


# --------------------------------------------------------------------------- #
# Opening one
# --------------------------------------------------------------------------- #
def open_picture(picture: Picture) -> Image.Image:
    """The part of the picture that Word shows, on white. ValueError when it cannot be opened."""
    try:
        image = Image.open(io.BytesIO(picture.content), formats=_FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("it is too large")
        image.load()
        if image.mode in ("RGBA", "LA", "P", "PA"):
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        image = image.convert("RGB")
        left, top, right, bottom = picture.crop
        box = (round(left * image.width), round(top * image.height),
               round((1 - right) * image.width), round((1 - bottom) * image.height))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("nothing of it is shown")
        return image.crop(box)
    except Exception as exc:  # noqa: BLE001 - Pillow raises many kinds for a file it cannot read
        raise ValueError(f"The picture cannot be opened: {exc}") from exc


def picture_as_png(docx_bytes: bytes, key: str) -> Optional[bytes]:
    """The picture with this key, drawn afresh as a PNG; None when the file has no such picture."""
    picture = next((p for p in all_pictures(docx_bytes) if p.key == key), None)
    if picture is None:
        return None
    try:
        image = open_picture(picture)
    except ValueError:
        return None
    image.thumbnail((MAX_SHOWN_SIDE, MAX_SHOWN_SIDE))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()

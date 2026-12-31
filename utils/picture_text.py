"""
Reading the text in a picture, with the text reader that is part of Windows.

A requirement in a Word file is sometimes a screenshot. This module turns such a picture into
text, on this computer, in a fraction of a second and with nothing to install. It says which
pictures are text and which are drawings: a drawing's few labels, read as text, are nonsense.

Two things the reader does not do by itself are done here:

* It returns loose lines, so a pasted table comes out column by column. The table's own ruled
  lines are found in the picture and the words put back into their cells.
* It leaves out signs it does not know ("Ra ≤ 0.4" becomes "Ra 0.4"). Ink that belongs to no word
  is marked ``[?]``, so a person sees that something is missing instead of trusting the number.

No model and no database. Everywhere but on Windows ``read_pictures`` reads nothing and says so.
"""

import base64
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from utils.docx_pictures import Picture, open_picture

logger = logging.getLogger(__name__)

TEXT = "text"
DRAWING = "drawing"
UNREAD = "unread"          # there is no text reader here, or it failed
UNOPENED = "unopened"      # a format or size that is not opened, so it cannot be shown either

UNKNOWN_SIGN = "[?]"

MAX_SIDE = 5000            # pixels, after enlarging
MIN_SIZE = (60, 14)        # longer and shorter side; smaller is a bullet or an icon
MAX_PICTURES = 500         # in one document
_BATCH_PIXELS = 100_000_000
TIMEOUT_SECONDS = 300

_DARK = 150                # grey level below which a pixel is ink
_MAX_STRAY_INK = 0.30      # of a text picture's ink that may lie outside its words and rules
_MIN_WORDS, _MIN_LETTERS = 4, 12       # fewer is a logo or a label
# In pixels of the enlarged picture, where a letter is about 40 high.
_RULE_RUN = 70             # an unbroken straight line at least this long is ruled, not written
_SLANT = 7                 # how far a ruled line of a scan may drift
_MARGIN = 20

Box = Tuple[int, int, int, int]          # left, top, right, bottom


@dataclass
class PictureText:
    kind: str
    rows: List[str] = field(default_factory=list)      # a table row's cells are joined with " | "

    @property
    def text(self) -> str:
        """All of it as one line, the rows set apart."""
        out = ""
        for row in self.rows:
            sentence = out.endswith(":") or (out.endswith(".") and " | " not in row)
            apart = " " if sentence else "; "
            out += (apart if out else "") + row
        return out


@dataclass
class Word:
    text: str
    box: Box


# --------------------------------------------------------------------------- #
# The reader
# --------------------------------------------------------------------------- #
# The folder comes in through the environment, so no name is ever part of the script.
_SCRIPT = r"""
$ErrorActionPreference='Stop'
$dir=$env:URS_PICTURES
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]|Out-Null
[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]|Out-Null
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Graphics,ContentType=WindowsRuntime]|Out-Null
$asTask=([System.WindowsRuntimeSystemExtensions].GetMethods()|Where-Object{$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
function Wait-Operation($op,$type){$t=$asTask.MakeGenericMethod($type).Invoke($null,@($op));$t.Wait(-1)|Out-Null;$t.Result}
$engine=[Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if($null -eq $engine){throw 'Windows has no text recognition language installed'}
$all=@{}
foreach($file in Get-ChildItem -LiteralPath $dir -Filter *.png){
 try{
  $f=Wait-Operation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($file.FullName)) ([Windows.Storage.StorageFile])
  $s=Wait-Operation ($f.OpenAsync(0)) ([Windows.Storage.Streams.IRandomAccessStream])
  $d=Wait-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder])
  $b=Wait-Operation ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
  $r=Wait-Operation ($engine.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])
  $words=@(foreach($l in $r.Lines){foreach($w in $l.Words){$q=$w.BoundingRect;,@($w.Text,[int]$q.X,[int]$q.Y,[int]($q.X+$q.Width),[int]($q.Y+$q.Height))}})
  $all[$file.BaseName]=$words
  $s.Dispose()
 }catch{}
}
[IO.File]::WriteAllText((Join-Path $dir 'words.json'),(ConvertTo-Json $all -Depth 5 -Compress),(New-Object Text.UTF8Encoding $false))
"""


def _recognise(folder: Path) -> Dict[str, List[Word]]:
    """Every word in every ``*.png`` of ``folder``, by file name. Raises RuntimeError if it cannot."""
    if sys.platform != "win32":
        raise RuntimeError("Reading text in pictures needs Windows")
    command = base64.b64encode(_SCRIPT.encode("utf-16-le")).decode("ascii")
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
            capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
            env={**os.environ, "URS_PICTURES": str(folder)})
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"The Windows text reader did not run: {exc}") from exc
    result = folder / "words.json"
    if not result.exists():
        raise RuntimeError(f"The Windows text reader failed: {(done.stderr or '').strip()[:300]}")
    found = json.loads(result.read_text(encoding="utf-8"))
    return {name: [Word(str(w[0]), tuple(w[1:5])) for w in words or []]
            for name, words in found.items()}


# --------------------------------------------------------------------------- #
# Putting the words back in their places
# --------------------------------------------------------------------------- #
def _spread(marks: np.ndarray, axis: int, by: int) -> np.ndarray:
    """The marks thickened along ``axis``, so a slightly slanted line still counts as one."""
    out = marks.copy()
    for step in range(1, by + 1):
        if axis == 0:
            out[step:] |= marks[:-step]
            out[:-step] |= marks[step:]
        else:
            out[:, step:] |= marks[:, :-step]
            out[:, :-step] |= marks[:, step:]
    return out


def _long_runs(ink: np.ndarray, axis: int) -> np.ndarray:
    """The ink that is part of an unbroken straight run along ``axis``: ruled lines, not letters."""
    lines = ink if axis == 1 else ink.T
    padded = np.zeros((lines.shape[0], lines.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = lines
    change = np.diff(padded, axis=1)
    rows, starts = np.nonzero(change == 1)
    _, ends = np.nonzero(change == -1)
    marks = np.zeros((lines.shape[0], lines.shape[1] + 1), dtype=np.int32)
    long = ends - starts >= _RULE_RUN
    np.add.at(marks, (rows[long], starts[long]), 1)
    np.add.at(marks, (rows[long], ends[long]), -1)
    runs = np.cumsum(marks, axis=1)[:, :-1] > 0
    return runs if axis == 1 else runs.T


@dataclass
class _Ink:
    """The picture's ink, told apart: horizontal rules, vertical rules, and everything else."""
    across: np.ndarray
    down: np.ndarray
    loose: np.ndarray

    @classmethod
    def of(cls, ink: np.ndarray) -> "_Ink":
        across, down = _long_runs(ink, 1), _long_runs(ink, 0)
        rules = _spread(across, 0, 3) | _spread(down, 1, 3)
        return cls(_spread(across, 0, _SLANT), _spread(down, 1, _SLANT), ink & ~rules)


def _between_rules(ink: _Ink, box: Box, axis: int) -> List[Tuple[int, int]]:
    """The stretches between ruled lines that cross ``box``: rows for axis 0, columns for axis 1."""
    left, top, right, bottom = box
    area = (ink.across if axis == 0 else ink.down)[top:bottom, left:right]
    if min(area.shape) < 12:
        return []
    ruled = area.mean(axis=1 - axis) >= 0.85
    start, stretches = 0, []
    for i in range(len(ruled) + 1):
        if i == len(ruled) or ruled[i]:
            if i - start >= 10:
                stretches.append((start, i))
            start = i + 1
    return stretches if ruled.any() else []


def _cells(ink: _Ink, box: Box, axis: int = 0, depth: int = 0):
    """``box`` cut at its ruled lines, again and again: a nested list with boxes at the ends."""
    if depth < 8:
        for cut in (axis, 1 - axis):
            parts = _between_rules(ink, box, cut)
            left, top, right, bottom = box
            boxes = [(left, top + a, right, top + b) if cut == 0 else (left + a, top, left + b, bottom)
                     for a, b in parts]
            if boxes:
                return cut, [_cells(ink, b, 1 - cut, depth + 1) for b in boxes]
    return None, box


def _has_sign(ink: _Ink, box: Box, height: int) -> bool:
    """Whether a stretch beside a word holds something the size of a character."""
    left, top, right, bottom = box
    if right - left < 0.35 * height:
        return False
    area = ink.loose[max(top, 0):bottom, max(left, 0):right]
    if area.size == 0:
        return False
    tall = area.any(axis=1).sum() >= 0.4 * height
    wide = area.any(axis=0).sum() >= 0.3 * height
    return bool(tall and wide)


def _lines(ink: _Ink, words: Sequence[Word], box: Box) -> List[Tuple[str, Box]]:
    """The words inside ``box`` as lines, top to bottom, with ``[?]`` where a sign was not read."""
    left, top, right, bottom = box
    inside = [w for w in words if left <= (w.box[0] + w.box[2]) / 2 <= right
              and top <= (w.box[1] + w.box[3]) / 2 <= bottom]
    lines: List[List[Word]] = []
    for word in sorted(inside, key=lambda w: (w.box[1] + w.box[3]) / 2):
        middle = (word.box[1] + word.box[3]) / 2
        if lines and min(w.box[1] for w in lines[-1]) < middle < max(w.box[3] for w in lines[-1]):
            lines[-1].append(word)
        else:
            lines.append([word])

    out = []
    for line in lines:
        line.sort(key=lambda w: w.box[0])
        heights = sorted(w.box[3] - w.box[1] for w in line)
        height = max(heights[len(heights) // 2], 8)
        line_top, line_bottom = min(w.box[1] for w in line), max(w.box[3] for w in line)
        parts, end = [], left + 4
        for word in line:
            if _has_sign(ink, (end + 2, line_top, word.box[0] - 2, line_bottom), height):
                parts.append(UNKNOWN_SIGN)
            parts.append(word.text)
            end = word.box[2]
        if _has_sign(ink, (end + 2, line_top, right - 4, line_bottom), height):
            parts.append(UNKNOWN_SIGN)
        out.append((" ".join(parts), (line[0].box[0], line_top, end, line_bottom)))
    return out


def _flat(tree, ink, words) -> str:
    cut, content = tree
    if cut is None:
        return " ".join(text for text, _ in _lines(ink, words, content))
    return " ".join(filter(None, (_flat(part, ink, words) for part in content)))


def _rows(tree, ink, words) -> List[str]:
    """One entry per table row (cells joined with " | ") or per paragraph."""
    cut, content = tree
    if cut == 0:
        return [row for part in content for row in _rows(part, ink, words)]
    if cut == 1:
        # Left to right: a border at the edge of the picture leaves a lone cell, not a table.
        cells = [text for text in (_flat(part, ink, words) for part in content) if text]
        return [" | ".join(cells)] if cells else []

    rows: List[str] = []
    previous: Optional[Box] = None
    for text, box in _lines(ink, words, content):
        full = previous is not None and previous[2] >= content[0] + 0.75 * (content[2] - content[0])
        close = previous is not None and box[1] - previous[3] <= 1.5 * (box[3] - box[1])
        if rows and full and close and not rows[-1].endswith((".", ":")):
            rows[-1] += " " + text
        else:
            rows.append(text)
        previous = box
    return rows


# The headings of a table that numbers its rows: they are not a requirement.
_HEADINGS = re.compile(r"^(?:s[lr]?\W*)?nos?\W* \| ", re.I)
# "0.4 µm" is read as "0.4pm" or "0.4 prn". Nothing in a specification is measured in decimal picometres.
_MICRONS = re.compile(r"(\d[.,]\d+)\s*(?:pm|prn|[uµμ]m)\b")


def _understand(picture: Image.Image, words: Sequence[Word]) -> PictureText:
    dark = np.asarray(picture.convert("L")) < _DARK
    height, width = dark.shape
    ink = _Ink.of(dark)

    # Ink that is neither a word nor a ruled line. In a screenshot of text there is little.
    stray = ink.loose.copy()
    for left, top, right, bottom in (word.box for word in words):
        stray[max(top - 4, 0):bottom + 4, max(left - 4, 0):right + 4] = False
    share = stray.sum() / max(ink.loose.sum(), 1)

    letters = sum(ch.isalpha() for word in words for ch in word.text)
    if len(words) < _MIN_WORDS or letters < _MIN_LETTERS or share > _MAX_STRAY_INK:
        return PictureText(DRAWING)
    page = (_MARGIN, _MARGIN, width - _MARGIN, height - _MARGIN)
    rows = _rows(_cells(ink, page), ink, words)
    return PictureText(TEXT, [_MICRONS.sub("\\1 µm", " ".join(row.split()))
                             for row in rows if row and not _HEADINGS.match(row)])


# --------------------------------------------------------------------------- #
# Reading a document's pictures
# --------------------------------------------------------------------------- #
def _prepared(picture: Image.Image) -> Image.Image:
    """Large enough to read well, within what the reader accepts, with a margin around it."""
    longest = max(picture.size)
    # Screenshots come in at about 100 dots an inch; small ones are usually the blurry ones.
    wanted = 3 if longest <= 1000 else 2
    scale = min(wanted, MAX_SIDE / longest)
    if scale != 1:
        picture = picture.resize((max(1, round(picture.width * scale)),
                                  max(1, round(picture.height * scale))), Image.LANCZOS)
    page = Image.new("L", (picture.width + 2 * _MARGIN, picture.height + 2 * _MARGIN), 255)
    page.paste(picture.convert("L"), (_MARGIN, _MARGIN))
    return page


def _read_batch(pages: Dict[str, Image.Image], out: Dict[str, PictureText]) -> None:
    if not pages:
        return
    with tempfile.TemporaryDirectory(prefix="urs_pictures_", ignore_cleanup_errors=True) as folder:
        for key, page in pages.items():
            page.save(Path(folder) / f"{key}.png", compress_level=1)
        try:
            words = _recognise(Path(folder))
        except (RuntimeError, ValueError) as exc:
            logger.warning("Pictures were left unread: %s", exc)
            return
    for key, page in pages.items():
        if key in words:
            out[key] = _understand(page, words[key])


def read_pictures(pictures: Sequence[Picture]) -> Dict[str, PictureText]:
    """
    What each picture is, by its key. Icons are left out. Never raises: a picture that cannot be
    read is ``unread``, or ``unopened`` when it could not even be shown.
    """
    out: Dict[str, PictureText] = {}
    pages: Dict[str, Image.Image] = {}
    waiting = 0
    for number, picture in enumerate(pictures):
        key = picture.key
        try:
            image = open_picture(picture)
        except ValueError as exc:
            logger.info("Picture %s: %s", key, exc)
            out[key] = PictureText(UNOPENED)
            continue
        if max(image.size) < MIN_SIZE[0] or min(image.size) < MIN_SIZE[1]:
            continue
        out[key] = PictureText(UNREAD)
        if number >= MAX_PICTURES:
            continue
        pages[key] = _prepared(image)
        waiting += pages[key].width * pages[key].height
        if waiting >= _BATCH_PIXELS:
            _read_batch(pages, out)
            pages, waiting = {}, 0
    _read_batch(pages, out)
    return out

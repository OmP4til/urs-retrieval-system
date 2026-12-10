"""
Accepting an uploaded file: validate it, store it, and later find it again.

An upload waits on disk until a worker has processed it, so the API and the
worker never share memory - only a relative path in the job's arguments.

Layout: ``<uploads_dir>/<random id>/source<ext>``. The original filename is kept
only as the document's name (in the job arguments), never used as a path, so a
hostile or awkward name ("..\\x", "a:b.docx") cannot escape the folder or fail on
Windows. Each upload gets its own folder, so two files with the same name never
collide on disk.

This module has no web-framework dependency; the API turns ``UploadRejected``
into an HTTP error.
"""

import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Optional

# What the pipeline can read. .xlsx/.xls are deliberately absent: the Streamlit
# app offers them but this branch's parser rejects them, so they would only fail
# later inside a worker.
ALLOWED_EXTENSIONS = ('.docx', '.doc', '.pdf')

CHUNK_BYTES = 1024 * 1024
MAX_NAME_CHARS = 255

# The first bytes of each format. A file that does not look like its extension is
# refused up front, rather than failing minutes later inside a parser.
_OLE2 = b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'      # legacy Word 97-2003
_ZIP = b'PK\x03\x04'                              # OOXML (.docx)
_RTF = b'{\\rtf'                                  # Word also saves RTF as .doc


class UploadRejected(Exception):
    """The upload cannot be accepted. ``status`` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.message, self.status = message, status


@dataclass(frozen=True)
class StoredUpload:
    path: str              # relative to the uploads directory
    document_name: str     # the name the document is stored and matched under
    extension: str         # lower-case, with the dot
    size: int


def clean_document_name(filename: Optional[str]) -> str:
    """
    The document's name: the final path component, without control characters.

    Browsers send only a bare name, but a client can send anything. Names stay as
    the user wrote them (spaces, brackets) because the name is the document's
    identity in the library.
    """
    name = re.split(r'[\\/]', filename or '')[-1]
    name = ''.join(ch for ch in name if ch >= ' ' and ch != '\x7f').strip()
    if not name or name.startswith('.') and '.' not in name[1:]:
        raise UploadRejected("The file has no usable name.", 400)
    if len(name) > MAX_NAME_CHARS:
        raise UploadRejected(f"The file name is longer than {MAX_NAME_CHARS} characters.", 400)
    return name


def validate_extension(document_name: str) -> str:
    ext = Path(document_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        hint = (" Excel files are not supported on this branch." if ext in ('.xlsx', '.xls') else "")
        raise UploadRejected(
            f"Unsupported file type '{ext or document_name}'. "
            f"Accepted: {', '.join(ALLOWED_EXTENSIONS)}.{hint}", 415)
    return ext


def looks_like(ext: str, head: bytes) -> bool:
    """True when the first bytes are plausible for the extension."""
    if ext == '.docx':
        return head.startswith(_ZIP)
    if ext == '.pdf':
        return b'%PDF' in head[:1024]          # the spec allows a short preamble
    if ext == '.doc':
        return head.startswith((_OLE2, _ZIP, _RTF))
    return False


def store_upload(source: BinaryIO, filename: Optional[str], uploads_dir: Path,
                 max_bytes: int) -> StoredUpload:
    """
    Validate and save an upload. Raises ``UploadRejected`` and leaves nothing
    behind on any failure.
    """
    document_name = clean_document_name(filename)
    ext = validate_extension(document_name)

    folder_id = uuid.uuid4().hex
    folder = Path(uploads_dir) / folder_id
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / f"source{ext}"

    size = 0
    try:
        with open(target, 'wb') as out:
            while True:
                chunk = source.read(CHUNK_BYTES)
                if not chunk:
                    break
                if size == 0 and not looks_like(ext, chunk[:1100]):
                    raise UploadRejected(
                        f"The content of '{document_name}' does not look like a "
                        f"{ext} file.", 415)
                size += len(chunk)
                if size > max_bytes:
                    raise UploadRejected(
                        f"The file is larger than the {max_bytes // (1024 * 1024)} MB limit.", 413)
                out.write(chunk)
        if size == 0:
            raise UploadRejected("The file is empty.", 400)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise

    return StoredUpload(path=f"{folder_id}/source{ext}", document_name=document_name,
                        extension=ext, size=size)


def resolve_upload(relative_path: str, uploads_dir: Path) -> Path:
    """
    The absolute path of a stored upload, which must be inside ``uploads_dir``.

    The path arrives in a job's arguments; refusing anything that resolves
    elsewhere means a bad job can never make a worker read an arbitrary file.
    """
    root = Path(uploads_dir).resolve()
    candidate = (root / relative_path).resolve()
    if root not in candidate.parents:
        raise ValueError(f"Upload path escapes the uploads directory: {relative_path!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Upload not found: {relative_path}")
    return candidate


def delete_upload(relative_path: str, uploads_dir: Path) -> None:
    """Remove an upload's folder. Missing is fine; anything outside the uploads dir is refused."""
    root = Path(uploads_dir).resolve()
    folder = (root / relative_path).resolve().parent
    if root not in folder.parents:
        raise ValueError(f"Upload path escapes the uploads directory: {relative_path!r}")
    shutil.rmtree(folder, ignore_errors=True)

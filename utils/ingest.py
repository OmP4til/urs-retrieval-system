"""
Turning an uploaded file into stored requirements.

    parse  ->  structure requirements  ->  pair comments  ->  store

This is the whole pipeline as a plain function, so a background worker can run
it and tests can drive it with fakes. It does not enqueue anything or touch the
job tables - ``utils.jobs`` wraps it.

Heavy modules (the extractors import the embedding stack) are imported inside
the functions, so importing this module is cheap.
"""

import logging
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

MODE_MATCH = "match"        # store the requirements, then match them
MODE_STORE = "store"        # store the requirements only
MODE_COMMENTS = "comments"  # read the reviewers' comments; store nothing
MODES = (MODE_MATCH, MODE_STORE, MODE_COMMENTS)

# A document that yields less text than this was not read.
MIN_TEXT_CHARS = 100

# Called as progress(stage, done, total).
ProgressCallback = Callable[[str, int, int], None]


class IngestError(Exception):
    """The document could not be turned into requirements. The message is user-facing."""


def read_document(path: Path, processor) -> Tuple[str, Optional[bytes], Dict[str, list]]:
    """
    Read a document into text, and keep the DOCX bytes comments are read from.

    Word documents have a native text layer and are read directly. A legacy
    ``.doc`` is converted to ``.docx`` first (comments survive the trip). A PDF
    that contains its text is read directly too, with its comments; a scan goes
    through the OCR model, which is the slow path.

    Returns ``(text, docx_bytes, pdf_comments)``; ``docx_bytes`` is None for a PDF,
    and ``pdf_comments`` is empty for anything else.
    """
    ext = path.suffix.lower()

    if ext == '.docx':
        from utils.extractors import extract_text_from_docx
        return extract_text_from_docx(str(path)), path.read_bytes(), {}

    if ext == '.doc':
        from utils.extractors import extract_text_from_docx
        from utils.unlimited_ocr_processor import convert_doc_to_docx
        try:
            converted = Path(convert_doc_to_docx(str(path)))
        except RuntimeError as exc:
            raise IngestError(f"Could not read the legacy .doc file: {exc}") from exc
        try:
            return extract_text_from_docx(str(converted)), converted.read_bytes(), {}
        finally:
            shutil.rmtree(converted.parent, ignore_errors=True)

    if ext == '.pdf':
        from utils.pdf_text import read_pdf
        content = read_pdf(path)
        if content is not None:
            return content.text, None, content.comments
        return processor.parse_document(str(path)), None, {}

    raise IngestError(f"Unsupported file type: {ext}")


def _abbreviations(docx_bytes: Optional[bytes], document_name: str) -> list:
    """A list that cannot be read is a list we do without: it never stops an upload."""
    if not docx_bytes:
        return []                                      # a PDF has no tables to read
    try:
        from utils.abbreviations import extract_abbreviations
        return extract_abbreviations(docx_bytes)
    except Exception as exc:  # noqa: BLE001 - see above
        logger.warning("Could not read the abbreviations in %s: %s", document_name, exc)
        return []


def ingest_document(path: Path, document_name: str, mode: str, processor, vectorstore,
                    progress: Optional[ProgressCallback] = None) -> Dict[str, Any]:
    """
    Run the whole pipeline for one file and return a JSON-ready summary.

    Args:
        path: the uploaded file on disk.
        document_name: the name the document is stored (and later matched) under.
        mode: ``match`` and ``store`` save the requirements; ``comments`` only
            reads the reviewers' comments and saves nothing.
        processor: an ``UnlimitedOCRProcessor`` (its weights load only for scanned PDFs).
        vectorstore: a ``PostgresVectorStoreGemini``; only used by the saving modes.
        progress: optional ``progress(stage, done, total)``.

    Raises:
        IngestError: the document is unreadable or empty, or saving failed.
    """
    if mode not in MODES:
        raise IngestError(f"Unknown mode '{mode}'.")

    def report(stage: str, done: int = 0, total: int = 1) -> None:
        if progress:
            progress(stage, done, total)

    report("parsing")
    text, docx_bytes, pdf_comments = read_document(path, processor)
    if not text or len(text.strip()) < MIN_TEXT_CHARS:
        raise IngestError(
            "Could not extract meaningful text from the document "
            f"({len(text.strip()) if text else 0} characters read).")
    logger.info("Read %d characters from %s", len(text), document_name)
    report("parsing", 1, 1)

    if mode == MODE_COMMENTS:
        report("comments")
        items = processor.extract_comments_and_responses(
            full_document_text=text, document_name=document_name, file_bytes=docx_bytes,
            comments=pdf_comments)
        authors = sorted({c.get('author', 'Unknown')
                          for item in items for c in item.get('comments', [])
                          if isinstance(c, dict)})
        report("comments", 1, 1)
        return {
            'mode': mode,
            'document': {'id': None, 'name': document_name},
            'commented_requirements': items,
            'total_comments': sum(len(item.get('comments', [])) for item in items),
            'authors': authors,
        }

    report("structuring")
    extraction = processor.extract_requirements_with_comments_holistically(
        full_document_text=text, document_name=document_name, file_bytes=docx_bytes,
        comments=pdf_comments)
    requirements = extraction.get('requirements', [])
    pairs = extraction.get('requirement_comment_pairs', [])
    if not requirements:
        raise IngestError("No requirements were found in the document.")
    report("structuring", 1, 1)

    report("storing")
    if not vectorstore.add_requirements_with_individual_comments(
            requirement_comment_pairs=pairs, document_name=document_name):
        raise IngestError("The requirements could not be saved to the database.")
    stats = getattr(vectorstore, 'last_add_stats', None) or {}
    report("storing", 1, 1)

    return {
        # The document's own list of short forms. The worker files it; it is not part of the result.
        'abbreviations': _abbreviations(docx_bytes, document_name),
        # The Word file (a .doc as converted), for the worker to keep. Not part of the result either.
        'docx_bytes': docx_bytes,
        'mode': mode,
        'document': {'id': None, 'name': document_name},    # the caller looks the id up
        'extracted': len(requirements),
        'added': stats.get('added', len(requirements)),
        'skipped': stats.get('skipped', 0),
        'with_comments': sum(1 for p in pairs if p.get('comments')),
        'total_comments': extraction.get('total_comments', 0),
        'by_category': dict(Counter(r.get('category', 'unknown') for r in requirements)),
        'by_priority': dict(Counter(r.get('priority', 'unknown') for r in requirements)),
    }

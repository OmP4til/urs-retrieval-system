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
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional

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


@dataclass
class Source:
    """What was read from an uploaded file."""
    text: str
    docx_bytes: Optional[bytes] = None                              # None for a PDF
    pdf_comments: Dict[str, list] = field(default_factory=dict)     # empty for anything else
    pictures: Any = None                                            # DocumentPictures, for Word
    read_from: Optional[bytes] = None       # the Word file with its pictures' text typed in, if any


def _read_word(path: Path) -> Source:
    """A .docx: its text, with the text of its pictures where they stand."""
    from utils.document_pictures import DocumentPictures
    from utils.extractors import extract_text_from_docx
    docx_bytes = path.read_bytes()
    try:
        pictures = DocumentPictures.read(docx_bytes)
        typed_in = pictures.typed_in(docx_bytes)
    except Exception:  # noqa: BLE001 - an odd picture must not stop the text from being read
        logger.warning("The pictures in %s could not be read", path.name, exc_info=True)
        pictures, typed_in = DocumentPictures(), docx_bytes
    if typed_in is docx_bytes:
        return Source(extract_text_from_docx(str(path)), docx_bytes, pictures=pictures)
    with tempfile.TemporaryDirectory(prefix="urs_word_", ignore_cleanup_errors=True) as folder:
        copy = Path(folder) / "document.docx"
        copy.write_bytes(typed_in)
        return Source(extract_text_from_docx(str(copy)), docx_bytes, pictures=pictures,
                      read_from=typed_in)


def read_document(path: Path, processor) -> Source:
    """
    Read a document into text, and keep the DOCX bytes and pictures comments are read from.

    Word documents have a native text layer and are read directly. A legacy
    ``.doc`` is converted to ``.docx`` first (comments survive the trip). A PDF
    that contains its text is read directly too, with its comments; a scan goes
    through the OCR model, which is the slow path.
    """
    ext = path.suffix.lower()

    if ext == '.docx':
        return _read_word(path)

    if ext == '.doc':
        from utils.unlimited_ocr_processor import convert_doc_to_docx
        try:
            converted = Path(convert_doc_to_docx(str(path)))
        except RuntimeError as exc:
            raise IngestError(f"Could not read the legacy .doc file: {exc}") from exc
        try:
            return _read_word(converted)
        finally:
            shutil.rmtree(converted.parent, ignore_errors=True)

    if ext == '.pdf':
        from utils.pdf_text import read_pdf
        content = read_pdf(path)
        if content is not None:
            return Source(content.text, pdf_comments=content.comments)
        return Source(processor.parse_document(str(path)))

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


def _deviation_list(docx_bytes: Optional[bytes], document_name: str, pictures):
    """The file's rows when it is a Glatt deviation list (utils/deviation_list.py), or None."""
    if not docx_bytes:
        return None
    from utils.deviation_list import read_deviation_list
    try:
        found = read_deviation_list(docx_bytes, pictures)
    except Exception:  # noqa: BLE001 - an odd table must not stop an ordinary URS from being read
        logger.warning("Could not look for a deviation list in %s", document_name, exc_info=True)
        return None
    if found and not found.rows:
        raise IngestError(
            f"This deviation list has no readable wording for its {found.without_wording} answers, only "
            "clause numbers or pictures that could not be read, so they cannot be matched to anything. "
            "Upload the customer's URS with Glatt's comments in it instead.")
    return found


def _comments(source: Source, document_name: str) -> Dict[str, list]:
    """The comments to use instead of the ones ``docx_bytes`` gives: a PDF's, or those with pictures."""
    if source.docx_bytes is None or source.pictures is None or not source.pictures.texts:
        return source.pdf_comments
    from utils.unlimited_ocr_processor import _load_docx_comments
    try:
        return source.pictures.add_to_comments(source.docx_bytes,
                                               _load_docx_comments(source.docx_bytes))
    except Exception:  # noqa: BLE001 - the comments are then read without their pictures
        logger.warning("The pictures in the comments of %s could not be used", document_name,
                       exc_info=True)
        return {}


def _extract(processor, text: str, document_name: str, docx_bytes: Optional[bytes],
             comments: Dict[str, list], deviations, pictures=None,
             read_from: Optional[bytes] = None) -> Dict[str, Any]:
    if deviations is None:
        extraction = processor.extract_requirements_with_comments_holistically(
            full_document_text=text, document_name=document_name, file_bytes=docx_bytes,
            comments=comments, read_from=read_from)
        if pictures is not None:
            pictures.mark(extraction.get('requirements', []))
        return extraction
    from utils.deviation_list import as_pairs
    from utils.unlimited_ocr_processor import RequirementStructurer
    pairs = as_pairs(deviations, RequirementStructurer(), document_name)
    return {'requirements': [pair['requirement'] for pair in pairs],
            'requirement_comment_pairs': pairs,
            'total_comments': deviations.answered}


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
    source = read_document(path, processor)
    text, docx_bytes, pictures = source.text, source.docx_bytes, source.pictures
    if not text or len(text.strip()) < MIN_TEXT_CHARS:
        raise IngestError(
            "Could not extract meaningful text from the document "
            f"({len(text.strip()) if text else 0} characters read).")
    logger.info("Read %d characters from %s", len(text), document_name)
    deviations = _deviation_list(docx_bytes, document_name, pictures)
    comments = _comments(source, document_name) if deviations is None else {}
    report("parsing", 1, 1)

    if mode == MODE_COMMENTS:
        report("comments")
        if deviations is not None:
            pairs = _extract(processor, text, document_name, docx_bytes, {}, deviations)
            items = [{'requirement_text': pair['requirement']['text'], 'comments': pair['comments']}
                     for pair in pairs['requirement_comment_pairs'] if pair['comments']]
        else:
            items = processor.extract_comments_and_responses(
                full_document_text=text, document_name=document_name, file_bytes=docx_bytes,
                comments=comments)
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
    extraction = _extract(processor, text, document_name, docx_bytes, comments, deviations, pictures,
                          source.read_from)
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
        'updated': stats.get('updated', 0),     # of those: comments or pictures changed
        'with_comments': sum(1 for p in pairs if p.get('comments')),
        'total_comments': extraction.get('total_comments', 0),
        # Comments in the Word file that could not be placed on one requirement: {on, comment}.
        'unplaced_comments': extraction.get('unplaced_comments', []),
        'by_category': dict(Counter(r.get('category', 'unknown') for r in requirements)),
        'by_priority': dict(Counter(r.get('priority', 'unknown') for r in requirements)),
        # Answers in a deviation list that name their requirement only by number, so were left out.
        'answers_without_wording': deviations.without_wording if deviations else 0,
        # Requirements and comments whose text was read from a picture, for a person to check, and
        # pictures nothing could be read from.
        'read_from_pictures': sum(
            1 for p in pairs if p['requirement'].get('from_picture')
            or any(c.get('from_picture') for c in p.get('comments', []))),
        'unread_pictures': pictures.unread if pictures is not None else 0,
    }

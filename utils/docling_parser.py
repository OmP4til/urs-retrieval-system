"""
Docling-based document parsing.

Docling (https://github.com/docling-project/docling) reads DOCX, PDF, PPTX,
XLSX and HTML into a structured document model. This module converts that model
into the same "one line per paragraph, cells joined with ' | '" text layout the
rest of the pipeline already expects, so RequirementStructurer needs no changes.

Why the structured model rather than export_to_markdown(): the markdown export
pads table columns to a fixed width and packs several source rows into one very
wide line (median ~1,200 characters on a real URS, up to 10,000), which destroys
per-requirement granularity. Iterating tables cell by cell keeps one line per
source row.

Comments are NOT read here. Docling does not expose DOCX comment parts, so
comment extraction and pairing continue to come from
extractors.get_docx_comments_with_text_mapping(), independent of the parser.
"""

import io
import os
import logging
import re
import tempfile
from typing import List, Optional

logger = logging.getLogger(__name__)

_CONVERTER = None

# A cell that is exactly one requirement ID, e.g. "UR_TR-230".
_REQUIREMENT_ID_CELL = re.compile(r'[A-Z]{2,6}(?:_[A-Z]{1,6})+[-_ ]?\d{1,4}[a-z]?')


def _get_converter():
    """Build the DocumentConverter once - construction is not free."""
    global _CONVERTER
    if _CONVERTER is None:
        from docling.document_converter import DocumentConverter
        _CONVERTER = DocumentConverter()
        logger.info("Docling converter initialised")
    return _CONVERTER


def is_available() -> bool:
    """True when docling is installed and importable."""
    try:
        import docling.document_converter  # noqa: F401
        return True
    except Exception:
        return False


def _is_field_with_a_list(cells: List[str]) -> bool:
    """
    A "label | : | value" row whose value is a list of fragments, such as the materials of
    construction. Kept together, or each fragment would lose the label that says what it is.
    Lines that are whole sentences (ending in a full stop) are separate requirements and stay apart.
    """
    if len(cells) != 3 or cells[1] != ':':
        return False
    lines = [line.strip() for line in cells[2].splitlines() if line.strip()]
    return len(lines) > 1 and not any(line.endswith('.') for line in lines)


def _rows_from_table(table) -> List[str]:
    """
    Turn one Docling table into "cell | cell | cell" lines, one per source row.

    Cells are ordered by column offset. A merged cell repeats across the columns
    it spans, so consecutive duplicates are collapsed - the same guard the
    python-docx reader needs.
    """
    rows = {}
    for cell in table.data.table_cells:
        text = (cell.text or '').strip()
        if not text:
            continue
        rows.setdefault(cell.start_row_offset_idx, []).append(
            (cell.start_col_offset_idx, text))

    lines = []
    for row_idx in sorted(rows):
        ordered = [text for _, text in sorted(rows[row_idx])]
        deduped = []
        for text in ordered:
            if not deduped or deduped[-1] != text:
                deduped.append(text)
        # A row with its own requirement ID is one requirement, however many lines its cells
        # have. Left on separate lines, everything after the first would lose the ID and the
        # "Mandatory" column. Other rows keep their lines: one cell can list many requirements.
        if any(_REQUIREMENT_ID_CELL.fullmatch(text) for text in deduped):
            deduped = [' '.join(text.split()) for text in deduped]
        elif _is_field_with_a_list(deduped):
            deduped = deduped[:2] + ['; '.join(line.strip() for line in deduped[2].splitlines() if line.strip())]
        if deduped:
            lines.append(' | '.join(deduped))
    return lines


def _is_table(node) -> bool:
    return getattr(getattr(node, 'data', None), 'table_cells', None) is not None


def _inside_table(item, doc) -> bool:
    """Whether a text item is the content of a table cell (at any depth)."""
    parent = getattr(item, 'parent', None)
    while parent is not None:
        node = parent.resolve(doc)
        if _is_table(node):
            return True
        parent = getattr(node, 'parent', None)
    return False


def _lines_in_reading_order(doc) -> List[str]:
    """
    One line per paragraph and one per table row, in the order the document has them.

    Docling lists the text inside a table cell both as a text item of its own and as part of
    the table. Only the table is read, or everything in a table appears twice. Reading in order
    also keeps each table row under the heading it follows. A blank line sets each table apart,
    so RequirementStructurer does not glue the text around it onto its rows; paragraphs stay on
    adjacent lines, so a list keeps the sentence that introduces it.
    """
    lines = []
    for item, _level in doc.iterate_items():
        if _is_table(item):
            lines.extend([''] + _rows_from_table(item) + [''])
        elif not _inside_table(item, doc):
            text = (getattr(item, 'text', '') or '').strip()
            if text:
                lines.append(text)
    return lines


def parse_document(file_path: str) -> str:
    """
    Parse a document with Docling and return plain text.

    Raises whatever Docling raises; callers decide whether to fall back.
    """
    doc = _get_converter().convert(source=file_path).document
    result = '\n'.join(_lines_in_reading_order(doc)).strip()
    logger.info("Docling parsed %s -> %d characters", os.path.basename(file_path), len(result))
    return result


def parse_upload(uploaded_file, filename: str) -> str:
    """
    Parse an uploaded file-like object or path.

    Docling works from a path, so the bytes are written to a temporary file with
    the original suffix (it dispatches on extension).
    """
    if hasattr(uploaded_file, 'read'):
        uploaded_file.seek(0)
        data = uploaded_file.read()
        uploaded_file.seek(0)
    else:
        with open(uploaded_file, 'rb') as fh:
            data = fh.read()

    suffix = os.path.splitext(filename)[1] or '.docx'
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        return parse_document(tmp_path)
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

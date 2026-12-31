#!/usr/bin/env python3
"""
Re-extract stored documents so their comments are attributed correctly.

Comments used to be placed by similarity when their DOCX anchor could not be
located, and anchors sharing the same text merged into one. Both are fixed in
utils/comment_places.py, but rows already in the database still carry
the wrong attributions - the fix applies at extraction time, not to stored
data.

This deletes a document's rows and extracts it again from its source file.
It only touches documents whose source file it can find, and it reports what
changed. Run with --dry-run first.

Usage:
    python scripts/fix_comment_attribution.py --dry-run
    python scripts/fix_comment_attribution.py                 # all found
    python scripts/fix_comment_attribution.py --only "URS Coating*"
"""

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import psycopg2

from config import DATA_DIR, SAMPLES_DIR, PROJECT_ROOT
from utils.extractors import extract_text_from_docx, extract_text_from_file
from utils.postgres_vectorstore_gemini import PostgresVectorStoreGemini
from utils.unlimited_ocr_processor import (RequirementStructurer,
                                           _load_docx_comments,
                                           pair_word_comments,
                                           convert_doc_to_docx)

# Where a stored document's source file might live.
SEARCH_DIRS = [SAMPLES_DIR, DATA_DIR, PROJECT_ROOT]


def find_source(filename: str):
    """Locate the source file for a stored document name."""
    for directory in SEARCH_DIRS:
        candidate = Path(directory) / filename
        if candidate.exists():
            return candidate
    return None


def count_stored_comments(vectorstore, filename: str) -> int:
    """How many comments are currently stored against a document."""
    total = 0
    for row in vectorstore.search_requirements_by_document(filename):
        raw = row.get('comments')
        if not raw:
            continue
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            total += 1
            continue
        if isinstance(parsed, dict):
            total += len(parsed.get('comments', []) or [])
        elif isinstance(parsed, list):
            total += len(parsed)
    return total


def extract(source: Path, document_name: str):
    """Extract requirements and anchor-paired comments from one file."""
    raw = source.read_bytes()
    suffix = source.suffix.lower()

    if suffix == '.doc':
        # Legacy OLE2; convert to OOXML so both the text and the comment
        # parts are readable.
        converted = Path(convert_doc_to_docx(str(source)))
        raw = converted.read_bytes()
        suffix = '.docx'

    if suffix == '.docx':
        text = extract_text_from_docx(io.BytesIO(raw), document_name)
    else:
        text = extract_text_from_file(io.BytesIO(raw), document_name)

    requirements = RequirementStructurer().structure(text, document_name)
    pairs = [{'requirement': r, 'comments': []} for r in requirements]

    attached = 0
    if suffix == '.docx':
        structured = _load_docx_comments(raw)
        if structured:
            attached, _ = pair_word_comments(pairs, structured, raw, document_name)
            requirements = [pair['requirement'] for pair in pairs]

    return requirements, pairs, attached


def delete_document(vectorstore, filename: str) -> int:
    """Remove every stored row for one document. Returns rows deleted."""
    conn = psycopg2.connect(**vectorstore.connection_params)
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM requirements WHERE document_name = %s", (filename,))
        deleted = cur.rowcount
        conn.commit()
        cur.close()
        return deleted
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dry-run', action='store_true',
                        help="Report what would change without writing")
    parser.add_argument('--only', default=None,
                        help="Only documents whose name contains this text")
    args = parser.parse_args()

    vectorstore = PostgresVectorStoreGemini()
    documents = vectorstore.get_all_documents()

    if args.only:
        needle = args.only.strip('*').lower()
        documents = [d for d in documents if needle in d['filename'].lower()]

    print(f"\n{len(documents)} document(s) stored\n")

    found, missing = [], []
    for doc in documents:
        source = find_source(doc['filename'])
        (found if source else missing).append((doc, source))

    for doc, _ in missing:
        print(f"  SKIP  {doc['filename']}")
        print(f"        source file not found - looked in "
              f"{', '.join(str(d) for d in SEARCH_DIRS)}")

    if missing:
        print()

    for doc, source in found:
        name = doc['filename']
        print(f"  {name}")
        print(f"        source   {source}")

        before_reqs = doc['requirement_count']
        before_comments = count_stored_comments(vectorstore, name)

        requirements, pairs, attached = extract(source, name)

        print(f"        stored   {before_reqs} requirements, {before_comments} comments")
        print(f"        extract  {len(requirements)} requirements, {attached} comments")

        if args.dry_run:
            print("        dry run - nothing written\n")
            continue

        deleted = delete_document(vectorstore, name)
        ok = vectorstore.add_requirements_with_individual_comments(
            requirement_comment_pairs=pairs,
            document_name=name,
            skip_duplicates=True)

        after_comments = count_stored_comments(vectorstore, name)
        status = "ok" if ok else "FAILED"
        print(f"        rewrote  {deleted} rows deleted, "
              f"{after_comments} comments now stored [{status}]\n")

    if missing and not args.dry_run:
        print(f"{len(missing)} document(s) left untouched - "
              "their source files were not found.")


if __name__ == '__main__':
    main()

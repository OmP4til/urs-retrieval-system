#!/usr/bin/env python3
"""
Add the abbreviation lists of documents that were uploaded before the list was collected.

    python scripts/migrate_abbreviations.py "URS for IGL 1200L.docx" "another.docx"
    python scripts/migrate_abbreviations.py --list
    python scripts/migrate_abbreviations.py --list --csv abbreviations.csv

Uploads are deleted once read, so give it the original Word files. It only adds what is not listed
yet, so running it again changes nothing. Writes to the ``abbreviations`` table of the job queue
database and never touches the requirements database. Legacy ``.doc`` files are converted first.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.abbreviations import AbbreviationStore, extract_abbreviations  # noqa: E402


def read_docx_bytes(path: Path) -> bytes:
    if path.suffix.lower() != ".doc":
        return path.read_bytes()
    from utils.unlimited_ocr_processor import convert_doc_to_docx
    converted = Path(convert_doc_to_docx(str(path)))
    try:
        return converted.read_bytes()
    finally:
        shutil.rmtree(converted.parent, ignore_errors=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", type=Path, help="Word documents to read")
    parser.add_argument("--list", action="store_true", help="print the whole list")
    parser.add_argument("--csv", type=Path, help="with --list, write it to this file instead")
    args = parser.parse_args()

    store = AbbreviationStore()
    store.apply_schema()
    for path in args.files:
        pairs = extract_abbreviations(read_docx_bytes(path))
        print(f"{path.name}: {len(pairs)} listed, {store.add(pairs, path.name)} new")
    if not args.list:
        return
    rows = store.all()
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["abbreviation", "meaning", "first_document"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} entries written to {args.csv}")
    else:
        for row in rows:
            print(f"{row['abbreviation']:<14} {row['meaning']}")
        print(f"{len(rows)} entries")


if __name__ == "__main__":
    main()

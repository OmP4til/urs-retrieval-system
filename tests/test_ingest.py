"""
Tests for utils/ingest.py - turning a file into stored requirements.

A real .docx is generated (with a real Word comment) and put through the actual
parser, requirement structurer and comment pairing. Only the database store is
faked. Docling is switched off for speed; it is exercised by the real runs.

    python tests/test_ingest.py
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
config.DOC_PARSER = "python-docx"          # read per call by extract_text_from_docx

from docx import Document

from utils import ingest
from utils.ingest import IngestError, ingest_document
from utils.unlimited_ocr_processor import UnlimitedOCRProcessor

COMMENTED = ("The tablet coating system shall provide an inlet air temperature "
             "range of 40 to 80 degrees Celsius.")
OTHERS = [
    "All product contact parts shall be made of stainless steel 316L with material certificates.",
    "The control system shall record every alarm in an audit trail that cannot be edited.",
    "The supplier shall provide a factory acceptance test protocol before shipment of the machine.",
]


def make_docx(path: Path, comment: bool = True, paragraphs=None) -> Path:
    """A small requirements document; the first requirement carries a comment."""
    doc = Document()
    doc.add_paragraph("User Requirement Specification")
    texts = [COMMENTED] + OTHERS if paragraphs is None else paragraphs
    for i, text in enumerate(texts):
        run = doc.add_paragraph().add_run(text)
        if comment and i == 0:
            doc.add_comment(runs=[run], text="We comply: range is 30-90 C.",
                            author="Asha", initials="AS")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(path))
    return Path(path)


class FakeVectorStore:
    def __init__(self, ok=True, skipped=0):
        self.ok, self.skipped = ok, skipped
        self.pairs, self.document_name, self.last_add_stats = None, None, None

    def add_requirements_with_individual_comments(self, requirement_comment_pairs, document_name):
        self.pairs, self.document_name = requirement_comment_pairs, document_name
        self.last_add_stats = {'added': len(requirement_comment_pairs) - self.skipped,
                               'skipped': self.skipped, 'total': len(requirement_comment_pairs)}
        return self.ok


class PdfProcessor(UnlimitedOCRProcessor):
    """The real structurer, with the OCR model replaced by canned text."""

    def __init__(self, text):
        super().__init__(lazy=True)
        self._text = text
        self.parsed = []

    def parse_document(self, file_path, output_path=None):
        self.parsed.append(file_path)
        return self._text


def processor():
    return UnlimitedOCRProcessor(lazy=True)     # weights load only for a PDF


def run(tmp, mode="store", store=None, progress=None, name="Spec.docx", path=None, proc=None):
    path = path or make_docx(Path(tmp) / "source.docx")
    store = store if store is not None else FakeVectorStore()
    result = ingest_document(path, name, mode, proc or processor(), store, progress=progress)
    return result, store


# --------------------------------------------------------------------------- #
# Saving modes
# --------------------------------------------------------------------------- #
def test_a_docx_is_parsed_structured_and_stored():
    with tempfile.TemporaryDirectory() as tmp:
        result, store = run(tmp)

    assert store.document_name == "Spec.docx"
    texts = [p['requirement']['text'] for p in store.pairs]
    assert any('inlet air temperature' in t for t in texts)
    assert len(texts) >= 4                                   # all four requirements found
    assert result['extracted'] == len(texts) and result['added'] == len(texts)
    assert result['skipped'] == 0 and result['mode'] == 'store'
    assert result['document'] == {'id': None, 'name': 'Spec.docx'}


def test_the_word_comment_is_paired_with_its_own_requirement():
    with tempfile.TemporaryDirectory() as tmp:
        result, store = run(tmp)

    commented = [p for p in store.pairs if p['comments']]
    assert len(commented) == 1
    assert 'inlet air temperature' in commented[0]['requirement']['text']
    comment = commented[0]['comments'][0]
    assert comment['author'] == 'Asha' and 'We comply' in comment['comment_text']
    assert result['with_comments'] == 1 and result['total_comments'] == 1


def test_category_and_priority_counts_are_reported():
    with tempfile.TemporaryDirectory() as tmp:
        result, _ = run(tmp)
    assert sum(result['by_priority'].values()) == result['extracted']
    assert sum(result['by_category'].values()) == result['extracted']
    assert 'critical' in result['by_priority']               # "shall" => critical


def test_skipped_duplicates_are_reported():
    with tempfile.TemporaryDirectory() as tmp:
        result, _ = run(tmp, store=FakeVectorStore(skipped=2))
    assert result['skipped'] == 2 and result['added'] == result['extracted'] - 2


def test_progress_runs_through_the_stages_in_order():
    events = []
    with tempfile.TemporaryDirectory() as tmp:
        run(tmp, progress=lambda stage, done, total: events.append((stage, done, total)))
    assert events == [('parsing', 0, 1), ('parsing', 1, 1),
                      ('structuring', 0, 1), ('structuring', 1, 1),
                      ('storing', 0, 1), ('storing', 1, 1)]


# --------------------------------------------------------------------------- #
# Comments mode
# --------------------------------------------------------------------------- #
def test_comments_mode_reads_comments_and_stores_nothing():
    with tempfile.TemporaryDirectory() as tmp:
        path = make_docx(Path(tmp) / "source.docx")
        # No vector store at all: this mode must never touch it.
        result = ingest_document(path, "Spec.docx", "comments", processor(), None)

    assert result['mode'] == 'comments'
    assert result['total_comments'] == 1 and result['authors'] == ['Asha']
    item = result['commented_requirements'][0]
    assert 'inlet air temperature' in item['requirement_text']
    assert item['comments'][0]['author'] == 'Asha'


# --------------------------------------------------------------------------- #
# Other file types
# --------------------------------------------------------------------------- #
def test_a_pdf_goes_through_the_ocr_processor_and_has_no_comments():
    text = "\n".join([COMMENTED] + OTHERS)
    proc = PdfProcessor(text)
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "source.pdf"
        pdf.write_bytes(b'%PDF-1.7 not read: the processor is canned')
        result, store = run(tmp, name="Scan.pdf", path=pdf, proc=proc)

    assert proc.parsed == [str(pdf)]
    assert result['extracted'] >= 4 and result['total_comments'] == 0
    assert not any(p['comments'] for p in store.pairs)


def test_a_legacy_doc_is_converted_read_and_its_temp_files_removed():
    import utils.unlimited_ocr_processor as module
    original = module.convert_doc_to_docx
    converted_dirs = []

    def fake_convert(src, out_dir=None):
        folder = Path(tempfile.mkdtemp(prefix="doc2docx_test_"))
        converted_dirs.append(folder)
        return str(make_docx(folder / "converted.docx"))

    module.convert_doc_to_docx = fake_convert
    try:
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "source.doc"
            doc.write_bytes(b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1 legacy')
            result, store = run(tmp, name="Old.doc", path=doc)
    finally:
        module.convert_doc_to_docx = original

    assert result['extracted'] >= 4
    assert result['with_comments'] == 1                  # comments survive the conversion
    assert converted_dirs and not converted_dirs[0].exists()


def test_a_failed_doc_conversion_is_reported_clearly():
    import utils.unlimited_ocr_processor as module
    original = module.convert_doc_to_docx

    def broken(src, out_dir=None):
        raise RuntimeError("Word is not installed")

    module.convert_doc_to_docx = broken
    try:
        with tempfile.TemporaryDirectory() as tmp:
            doc = Path(tmp) / "source.doc"
            doc.write_bytes(b'\xd0\xcf\x11\xe0 x')
            try:
                run(tmp, name="Old.doc", path=doc)
            except IngestError as exc:
                assert "legacy .doc" in str(exc) and "Word is not installed" in str(exc)
                return
    finally:
        module.convert_doc_to_docx = original
    raise AssertionError("expected IngestError")


# The real convert_doc_to_docx, with only the Word subprocess faked. A real run showed Word
# can refuse a perfectly ordinary .doc ("Office has detected a problem with this file").
class _Proc:
    def __init__(self, stdout="", stderr=""):
        self.stdout, self.stderr = stdout, stderr


def _with_fake_word(fake_run, work):
    import subprocess
    import utils.unlimited_ocr_processor as module
    original = subprocess.run
    subprocess.run = fake_run
    try:
        return work(module)
    finally:
        subprocess.run = original


def _converter_folders():
    return {p for p in Path(tempfile.gettempdir()).glob("doc2docx_*")}


def test_a_refusal_by_word_is_reported_with_words_own_message_and_leaves_no_folder():
    before = _converter_folders()
    with tempfile.TemporaryDirectory() as tmp:
        doc = Path(tmp) / "source.doc"
        doc.write_bytes(b'\xd0\xcf\x11\xe0 x')

        def work(module):
            try:
                module.convert_doc_to_docx(str(doc))
            except RuntimeError as exc:
                return str(exc)

        message = _with_fake_word(lambda *a, **k: _Proc("ERR: Office has detected a problem with this file."), work)

    assert message and "Office has detected a problem" in message and "Re-save the file as .docx" in message
    assert _converter_folders() == before, "a failed conversion left its temp folder behind"


def _script_sent_to_word(folder_name):
    """The PowerShell script convert_doc_to_docx hands to Word for a file in a folder with this name."""
    sent = []

    def fake_run(command, *args, **kwargs):
        sent.append(command[-1])
        return _Proc("ERR: stopped here")      # nothing to convert: only the script matters

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / folder_name
        folder.mkdir()
        doc = folder / "source.doc"
        doc.write_bytes(b'\xd0\xcf\x11\xe0 x')

        def work(module):
            try:
                module.convert_doc_to_docx(str(doc))
            except RuntimeError:
                pass

        _with_fake_word(fake_run, work)
    return sent[0]


def test_word_opens_an_upload_with_its_macros_switched_off():
    script = _script_sent_to_word("plain")
    # 3 = msoAutomationSecurityForceDisable, set before any document is opened.
    assert "$w.AutomationSecurity=3" in script
    assert script.index("AutomationSecurity=3") < script.index("Documents.Open")


def test_word_is_not_left_asking_about_personal_information_when_it_saves():
    script = _script_sent_to_word("plain")
    # A real upload had this setting on: Word showed a warning nobody could see and waited for ever.
    assert "$d.RemovePersonalInformation=$false" in script
    assert script.index("Documents.Open") < script.index("RemovePersonalInformation=$false") < script.index("SaveAs2")


def test_a_quote_in_the_path_cannot_end_the_powershell_string():
    script = _script_sent_to_word("O'Brien'); Write-Output 'x")
    # Every quote in the path is doubled, so it stays inside the string.
    assert "O''Brien''); Write-Output ''x" in script
    assert "O'Brien')" not in script


def test_word_not_starting_at_all_leaves_no_folder_either():
    before = _converter_folders()
    with tempfile.TemporaryDirectory() as tmp:
        doc = Path(tmp) / "source.doc"
        doc.write_bytes(b'\xd0\xcf\x11\xe0 x')

        def not_found(*a, **k):
            raise OSError("powershell not found")

        def work(module):
            try:
                module.convert_doc_to_docx(str(doc))
            except RuntimeError as exc:
                return str(exc)

        message = _with_fake_word(not_found, work)

    assert message and "Could not run Word" in message
    assert _converter_folders() == before


def test_a_successful_conversion_keeps_its_folder_for_the_caller_to_read_and_remove():
    with tempfile.TemporaryDirectory() as tmp:
        doc = Path(tmp) / "source.doc"
        doc.write_bytes(b'\xd0\xcf\x11\xe0 x')

        def word_succeeds(args, **kwargs):
            # the converter's script names the output file; create it as Word would
            script = args[-1]
            target = script.split("SaveAs2('")[1].split("'")[0]
            Path(target).write_bytes(b"docx")
            return _Proc("OK")

        result = _with_fake_word(word_succeeds, lambda module: module.convert_doc_to_docx(str(doc)))

    try:
        assert Path(result).read_bytes() == b"docx" and result.endswith(".docx")
    finally:
        shutil.rmtree(Path(result).parent, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Failures
# --------------------------------------------------------------------------- #
def test_a_document_with_almost_no_text_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        path = make_docx(Path(tmp) / "source.docx", comment=False, paragraphs=["Too short."])
        try:
            run(tmp, path=path)
        except IngestError as exc:
            assert "meaningful text" in str(exc)
            return
    raise AssertionError("expected IngestError")


def test_a_document_without_requirements_is_rejected_and_nothing_is_stored():
    prose = ["The garden is green and the afternoon is calm. Birds sing in the old trees "
             "beside the quiet river. Everyone enjoyed a pleasant walk along the path."]
    store = FakeVectorStore()
    with tempfile.TemporaryDirectory() as tmp:
        path = make_docx(Path(tmp) / "source.docx", comment=False, paragraphs=prose)
        try:
            run(tmp, path=path, store=store)
        except IngestError as exc:
            assert "No requirements" in str(exc)
        else:
            raise AssertionError("expected IngestError")
    assert store.pairs is None


def test_a_failed_database_save_is_an_error_not_a_silent_success():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            run(tmp, store=FakeVectorStore(ok=False))
        except IngestError as exc:
            assert "could not be saved" in str(exc)
            return
    raise AssertionError("expected IngestError")


def test_an_unknown_mode_is_rejected_before_any_work():
    try:
        ingest_document(Path("does-not-matter.docx"), "x.docx", "bogus", processor(), None)
    except IngestError as exc:
        assert "Unknown mode" in str(exc)
        return
    raise AssertionError("expected IngestError")


def test_an_unsupported_extension_is_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "source.txt"
        path.write_text("x" * 500)
        try:
            run(tmp, path=path)
        except IngestError as exc:
            assert "Unsupported" in str(exc)
            return
    raise AssertionError("expected IngestError")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

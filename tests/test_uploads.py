"""
Tests for utils/uploads.py - validating and storing an uploaded file.

Everything runs in a temporary directory.

    python tests/test_uploads.py
"""

import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import uploads
from utils.uploads import UploadRejected

DOCX = b'PK\x03\x04' + b'x' * 200
PDF = b'%PDF-1.7\n' + b'x' * 200
DOC = b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1' + b'x' * 200
MB = 1024 * 1024


def store(data, name, directory, max_bytes=10 * MB):
    return uploads.store_upload(io.BytesIO(data), name, Path(directory), max_bytes)


def rejected(data, name, directory, max_bytes=10 * MB):
    try:
        store(data, name, directory, max_bytes)
    except UploadRejected as exc:
        return exc
    raise AssertionError("expected the upload to be rejected")


def files_under(directory):
    return [p for p in Path(directory).rglob('*') if p.is_file()]


# --------------------------------------------------------------------------- #
# Names
# --------------------------------------------------------------------------- #
def test_the_name_is_the_last_path_component():
    assert uploads.clean_document_name("URS Rev 1 (final).docx") == "URS Rev 1 (final).docx"
    assert uploads.clean_document_name("C:\\Users\\x\\spec.docx") == "spec.docx"
    assert uploads.clean_document_name("../../etc/spec.docx") == "spec.docx"


def test_control_characters_are_stripped_from_names():
    assert uploads.clean_document_name("sp\x00ec\n.docx") == "spec.docx"


def test_unusable_names_are_rejected():
    for bad in (None, "", "   ", "/", ".docx", "\x00\x01"):
        try:
            uploads.clean_document_name(bad)
        except UploadRejected as exc:
            assert exc.status == 400
        else:
            raise AssertionError(f"{bad!r} should be rejected")


def test_a_very_long_name_is_rejected():
    try:
        uploads.clean_document_name("a" * 300 + ".docx")
    except UploadRejected as exc:
        assert exc.status == 400
    else:
        raise AssertionError("expected rejection")


# --------------------------------------------------------------------------- #
# Extensions and content
# --------------------------------------------------------------------------- #
def test_accepted_extensions_ignore_case():
    assert uploads.validate_extension("A.DOCX") == ".docx"
    assert uploads.validate_extension("a.Pdf") == ".pdf"
    assert uploads.validate_extension("a.doc") == ".doc"


def test_excel_is_refused_with_an_explanation():
    for name in ("a.xlsx", "a.xls"):
        try:
            uploads.validate_extension(name)
        except UploadRejected as exc:
            assert exc.status == 415 and "Excel" in exc.message
        else:
            raise AssertionError("expected rejection")


def test_other_types_and_missing_extensions_are_refused():
    for name in ("a.txt", "a.exe", "noextension"):
        try:
            uploads.validate_extension(name)
        except UploadRejected as exc:
            assert exc.status == 415
        else:
            raise AssertionError(f"{name} should be rejected")


def test_content_must_match_the_extension():
    assert uploads.looks_like('.docx', DOCX) and not uploads.looks_like('.docx', PDF)
    assert uploads.looks_like('.pdf', PDF) and not uploads.looks_like('.pdf', DOCX)
    assert uploads.looks_like('.pdf', b'\n\n  junk before ' + PDF)        # short preamble is legal
    assert uploads.looks_like('.doc', DOC) and uploads.looks_like('.doc', DOCX)
    assert uploads.looks_like('.doc', b'{\\rtf1\\ansi ...')               # Word saves RTF as .doc
    assert not uploads.looks_like('.doc', PDF)


# --------------------------------------------------------------------------- #
# Storing
# --------------------------------------------------------------------------- #
def test_a_valid_upload_is_stored_under_a_neutral_name():
    with tempfile.TemporaryDirectory() as d:
        stored = store(DOCX, "URS: Rev 1 (final) ?.docx", d)
        assert stored.document_name == "URS: Rev 1 (final) ?.docx"    # the name users see
        assert stored.extension == ".docx" and stored.size == len(DOCX)
        # ...but on disk it is a plain name, so it cannot fail or escape on Windows.
        assert stored.path.endswith("/source.docx")
        assert (Path(d) / stored.path).read_bytes() == DOCX


def test_two_uploads_with_the_same_name_do_not_collide():
    with tempfile.TemporaryDirectory() as d:
        a, b = store(DOCX, "same.docx", d), store(DOCX + b'2', "same.docx", d)
        assert a.path != b.path
        assert len(files_under(d)) == 2


def test_the_size_limit_is_enforced_and_nothing_is_left_behind():
    with tempfile.TemporaryDirectory() as d:
        exc = rejected(DOCX + b'y' * (2 * MB), "big.docx", d, max_bytes=1 * MB)
        assert exc.status == 413 and "1 MB" in exc.message
        assert files_under(d) == [] and list(Path(d).iterdir()) == []


def test_the_limit_is_checked_while_streaming_not_after():
    """A multi-chunk upload over the limit is cut off at the chunk that crosses it."""
    class Endless(io.RawIOBase):
        reads = 0

        def read(self, n=-1):
            Endless.reads += 1
            return DOCX[:4] + b'z' * (n - 4) if Endless.reads == 1 else b'z' * n

    with tempfile.TemporaryDirectory() as d:
        try:
            uploads.store_upload(Endless(), "big.docx", Path(d), max_bytes=3 * MB)
        except UploadRejected as exc:
            assert exc.status == 413
        else:
            raise AssertionError("expected rejection")
        assert Endless.reads <= 5          # stopped early; never read an unbounded stream


def test_empty_and_wrong_content_are_rejected_cleanly():
    with tempfile.TemporaryDirectory() as d:
        assert rejected(b'', "empty.docx", d).status == 400            # empty, not "wrong content"
        assert rejected(b'just text, not a zip', "fake.docx", d).status == 415
        assert rejected(PDF, "actually.docx", d).status == 415
        assert files_under(d) == [] and list(Path(d).iterdir()) == []


def test_empty_file_gets_a_clear_message():
    with tempfile.TemporaryDirectory() as d:
        exc = rejected(b'', "empty.pdf", d)
        assert exc.status == 400 and "empty" in exc.message.lower()


# --------------------------------------------------------------------------- #
# Finding and removing
# --------------------------------------------------------------------------- #
def test_resolve_finds_a_stored_upload():
    with tempfile.TemporaryDirectory() as d:
        stored = store(PDF, "a.pdf", d)
        assert uploads.resolve_upload(stored.path, Path(d)).read_bytes() == PDF


def test_resolve_refuses_to_leave_the_uploads_directory():
    with tempfile.TemporaryDirectory() as d:
        outside = Path(d).parent / "secret.docx"
        outside.write_bytes(DOCX)
        try:
            for bad in ("../secret.docx", "..\\secret.docx", str(outside)):
                try:
                    uploads.resolve_upload(bad, Path(d))
                except (ValueError, FileNotFoundError):
                    pass
                else:
                    raise AssertionError(f"{bad!r} must not resolve")
        finally:
            outside.unlink()


def test_resolve_reports_a_missing_file():
    with tempfile.TemporaryDirectory() as d:
        try:
            uploads.resolve_upload("deadbeef/source.docx", Path(d))
        except FileNotFoundError:
            return
        raise AssertionError("expected FileNotFoundError")


def test_delete_removes_the_whole_upload_folder_and_only_that():
    with tempfile.TemporaryDirectory() as d:
        keep, drop = store(DOCX, "keep.docx", d), store(DOCX, "drop.docx", d)
        uploads.delete_upload(drop.path, Path(d))
        assert (Path(d) / keep.path).exists() and not (Path(d) / drop.path).exists()
        uploads.delete_upload(drop.path, Path(d))          # already gone: no error


def test_delete_refuses_paths_outside_the_uploads_directory():
    with tempfile.TemporaryDirectory() as d:
        victim = Path(d).parent / "victim_folder"
        victim.mkdir(exist_ok=True)
        (victim / "keep.txt").write_text("keep")
        try:
            try:
                uploads.delete_upload("../victim_folder/keep.txt", Path(d))
            except ValueError:
                pass
            else:
                raise AssertionError("expected ValueError")
            assert (victim / "keep.txt").exists()
        finally:
            (victim / "keep.txt").unlink()
            victim.rmdir()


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

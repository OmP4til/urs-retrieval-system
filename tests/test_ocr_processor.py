"""
Tests for utils/unlimited_ocr_processor.py that need no model weights.

The model itself is replaced by a stand-in that behaves the way the real one does where it
matters here: it prints every token it generates.

    python tests/test_ocr_processor.py
"""

import io
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import unlimited_ocr_processor as module
from utils.unlimited_ocr_processor import (InsufficientMemoryError, UnlimitedOCRProcessor,
                                           _stdout_never_raises, require_free_memory)


class NarrowStdout(io.TextIOWrapper):
    """What stdout is when a worker's output is piped or redirected on Windows: cp1252, strict."""
    def __init__(self):
        self.raw_bytes = io.BytesIO()
        super().__init__(self.raw_bytes, encoding="cp1252", errors="strict", write_through=True)


class TalkativeModel:
    """Prints its tokens as the real model does, then returns the page text."""
    def __init__(self, text):
        self.text = text

    def infer(self, tokenizer, **kwargs):
        for token in self.text:
            print(token, flush=True, end="")
        return self.text

    infer_multi = infer


def processor_with(model):
    processor = UnlimitedOCRProcessor(lazy=True)
    processor.model, processor.tokenizer = model, object()          # load() is then a no-op
    return processor


def with_stdout(stream, work):
    original = sys.stdout
    sys.stdout = stream
    try:
        return work()
    finally:
        sys.stdout = original


def one_page(processor):
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "p.png"
        page.write_bytes(b"x")
        return processor.parse_images([str(page)])


def test_the_narrow_stdout_really_fails_on_a_micro_sign():
    """Guards the other tests: if this stopped failing they would prove nothing."""
    stream = NarrowStdout()
    try:
        with_stdout(stream, lambda: print("μ"))
    except UnicodeEncodeError:
        return
    raise AssertionError("cp1252 should not be able to encode a micro sign")


def test_a_page_with_characters_cp1252_lacks_is_read_through_a_piped_stdout():
    text = "Particle size shall be below 5 μm; temperature 80 °C → alarm."
    result = with_stdout(NarrowStdout(), lambda: one_page(processor_with(TalkativeModel(text))))
    assert "μm" in result and "→" in result, result


def test_the_returned_text_is_untouched_by_what_the_echo_could_not_print():
    stream = NarrowStdout()
    text = "Accuracy ± 0.5 μm"
    result = with_stdout(stream, lambda: one_page(processor_with(TalkativeModel(text))))
    assert "μ" in result and "±" in result
    assert b"?" in stream.raw_bytes.getvalue()          # the echo shows a stand-in for the micro sign


def test_stdout_is_given_back_exactly_as_it_was():
    stream = NarrowStdout()
    with_stdout(stream, lambda: one_page(processor_with(TalkativeModel("μ"))))
    assert stream.errors == "strict"


def test_stdout_is_restored_even_when_the_model_fails():
    class Broken:
        def infer(self, *a, **k):
            raise RuntimeError("model fell over")
        infer_multi = infer

    stream = NarrowStdout()
    try:
        with_stdout(stream, lambda: one_page(processor_with(Broken())))
    except RuntimeError:
        pass
    assert stream.errors == "strict"


def test_a_utf8_console_reads_and_is_given_back_unchanged():
    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    result = with_stdout(stream, lambda: one_page(processor_with(TalkativeModel("\u03bc"))))
    assert "\u03bc" in result and stream.errors == "strict"


def test_no_stdout_at_all_does_not_break_parsing():
    result = with_stdout(None, lambda: one_page(processor_with(TalkativeModel("plain text"))))
    assert "plain text" in result


def test_the_decorator_works_on_any_function_and_keeps_its_name():
    @_stdout_never_raises
    def documented(a, b=2):
        """doc"""
        return a + b
    assert documented(1, b=3) == 4 and documented.__name__ == "documented" and documented.__doc__ == "doc"


def with_free_gib(free, work):
    original = module._available_gib
    module._available_gib = lambda: free
    try:
        return work()
    finally:
        module._available_gib = original


def test_a_cpu_load_is_refused_when_less_than_the_minimum_is_free():
    try:
        with_free_gib(6.0, lambda: require_free_memory(7.0, "cpu"))
    except InsufficientMemoryError as exc:
        assert "6.0 GB free" in str(exc) and "7.0 GB needed" in str(exc) and "upload the PDF again" in str(exc)
        return
    raise AssertionError("6.0 GiB free should not be enough when 7.0 is required")


def test_a_cpu_load_goes_ahead_with_enough_free():
    with_free_gib(7.3, lambda: require_free_memory(7.0, "cpu"))
    with_free_gib(7.0, lambda: require_free_memory(7.0, "cpu"))        # exactly the minimum is enough


def test_the_check_can_be_switched_off_and_does_not_apply_to_a_gpu():
    with_free_gib(0.5, lambda: require_free_memory(0, "cpu"))
    with_free_gib(0.5, lambda: require_free_memory(7.0, "cuda"))


def test_the_insufficient_memory_error_is_a_runtime_error():
    assert issubclass(InsufficientMemoryError, RuntimeError)       # the jobs already treat these as a failed job


def test_load_checks_memory_before_it_loads_anything():
    processor = UnlimitedOCRProcessor(lazy=True, device="cpu", dtype=object(), min_free_gib=7.0)
    try:
        with_free_gib(1.0, processor.load)
    except InsufficientMemoryError:
        assert processor.model is None and processor.tokenizer is None
        return
    raise AssertionError("expected the load to be refused")


def test_the_environment_builds_a_processor_with_the_configured_minimum():
    import config
    assert module.build_processor_from_env().min_free_gib == config.UNLIMITED_OCR_MIN_FREE_GB == 7.0


FULL_HASH = "17613a82366d5139300f00cf8984aef90dbfe57f"


def load_with_fake_transformers(**processor_args):
    """Run a real load() against a stand-in `transformers`, and return what it was asked for."""
    calls = []

    class FakeModel:
        def eval(self):
            return self

        def cuda(self):
            return self

    class FakeAuto:
        @staticmethod
        def from_pretrained(name, **kwargs):
            calls.append((name, kwargs))
            return FakeModel()

    class FakeTokenizer(FakeAuto):
        pass

    fake = type(sys)("transformers")
    fake.AutoModel, fake.AutoTokenizer = FakeAuto, FakeTokenizer
    original = sys.modules.get("transformers")
    sys.modules["transformers"] = fake
    try:
        UnlimitedOCRProcessor(lazy=True, device="cuda", dtype=object(), **processor_args).load()
    finally:
        if original is None:
            del sys.modules["transformers"]
        else:
            sys.modules["transformers"] = original
    return calls


def test_the_default_revision_is_one_full_commit_hash():
    import re
    assert module.DEFAULT_MODEL_REVISION == FULL_HASH
    assert re.fullmatch(r"[0-9a-f]{40}", module.DEFAULT_MODEL_REVISION)


def test_the_tokenizer_and_the_weights_are_both_loaded_at_the_pinned_revision():
    calls = load_with_fake_transformers()
    assert len(calls) == 2                                        # tokenizer and model
    for name, kwargs in calls:
        assert name == "baidu/Unlimited-OCR"
        assert kwargs["revision"] == FULL_HASH, "remote code and weights must come from one commit"
        assert kwargs["trust_remote_code"] is True


def test_a_different_revision_is_passed_through_as_given():
    other = "8249d20b2822" + "0" * 28
    assert all(kw["revision"] == other for _, kw in load_with_fake_transformers(revision=other))


def test_a_local_folder_is_loaded_without_a_revision():
    with tempfile.TemporaryDirectory() as folder:
        calls = load_with_fake_transformers(model_name=folder)
    assert len(calls) == 2 and all("revision" not in kw for _, kw in calls)


def test_no_revision_means_the_default_branch_and_a_branch_name_is_warned_about():
    import logging

    class Capture(logging.Handler):
        def __init__(self):
            super().__init__()
            self.messages = []

        def emit(self, record):
            self.messages.append(record.getMessage())

    capture = Capture()
    module.logger.addHandler(capture)
    try:
        assert all("revision" not in kw for _, kw in load_with_fake_transformers(revision=None))
        assert not any("not a commit" in m for m in capture.messages)
        assert all(kw["revision"] == "main" for _, kw in load_with_fake_transformers(revision="main"))
        assert any("not a commit" in m and "'main'" in m for m in capture.messages)
    finally:
        module.logger.removeHandler(capture)


def test_the_environment_builds_a_processor_with_the_configured_revision():
    import config
    assert config.UNLIMITED_OCR_REVISION == FULL_HASH
    assert module.build_processor_from_env().revision == FULL_HASH


if __name__ == "__main__":
    tests =[(n, f) for n, f in sorted(globals().items())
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

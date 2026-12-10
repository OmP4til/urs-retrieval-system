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

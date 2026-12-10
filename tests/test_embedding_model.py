"""
Tests for utils/embedding_model.py - one embedding model per process.

No weights are read: a fake model stands in. The last tests build the real vector
store and the real semantic matcher together and check they share it, which is the
duplicate-load bug this module exists to prevent.

    python tests/test_embedding_model.py
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import embedding_model
from utils.embedding_model import DEFAULT_MODEL_NAME, get_embedding_model, reset_embedding_models


class FakeModel:
    """Counts how often it is built and how many encodes overlap."""

    built = 0

    def __init__(self, name="fake", encode_seconds=0.0):
        FakeModel.built += 1
        self.name = name
        self.encode_seconds = encode_seconds
        self.running = 0
        self.max_running = 0
        self._guard = threading.Lock()

    def encode(self, texts, **kwargs):
        with self._guard:
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        time.sleep(self.encode_seconds)
        with self._guard:
            self.running -= 1
        return ("encoded", texts, kwargs)

    def get_sentence_embedding_dimension(self):
        return 1024


def fresh():
    reset_embedding_models()
    FakeModel.built = 0


def loader(name):
    return FakeModel(name)


# --------------------------------------------------------------------------- #
# Loaded once
# --------------------------------------------------------------------------- #
def test_the_same_object_comes_back_and_it_is_built_once():
    fresh()
    first = get_embedding_model("m", loader=loader)
    second = get_embedding_model("m", loader=loader)
    assert first is second
    assert FakeModel.built == 1


def test_the_loader_is_not_called_again_once_a_model_exists():
    fresh()
    get_embedding_model("m", loader=loader)

    def must_not_run(name):
        raise AssertionError("the model was loaded a second time")

    assert get_embedding_model("m", loader=must_not_run).name == "m"


def test_different_models_are_kept_apart():
    fresh()
    a, b = get_embedding_model("a", loader=loader), get_embedding_model("b", loader=loader)
    assert a is not b and (a.name, b.name) == ("a", "b") and FakeModel.built == 2


def test_the_default_is_e5_large():
    assert DEFAULT_MODEL_NAME == "intfloat/e5-large-v2"


def test_many_threads_asking_at_once_cause_one_load():
    """Without the lock held across the load, each thread would start its own."""
    fresh()
    slow_builds = []

    def slow_loader(name):
        time.sleep(0.15)                    # a load takes seconds; make the race easy to hit
        slow_builds.append(name)
        return FakeModel(name)

    results, start = [], threading.Barrier(12)

    def ask():
        start.wait()
        results.append(get_embedding_model("m", loader=slow_loader))

    threads = [threading.Thread(target=ask) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(slow_builds) == 1
    assert len(results) == 12 and all(r is results[0] for r in results)


def test_a_failed_load_is_not_remembered_so_the_next_call_can_retry():
    fresh()
    attempts = []

    def flaky(name):
        attempts.append(name)
        if len(attempts) == 1:
            raise OSError("weights not downloaded yet")
        return FakeModel(name)

    try:
        get_embedding_model("m", loader=flaky)
    except OSError:
        pass
    else:
        raise AssertionError("expected the first load to fail")

    assert get_embedding_model("m", loader=flaky).name == "m"
    assert len(attempts) == 2


def test_reset_forgets_every_model():
    fresh()
    first = get_embedding_model("m", loader=loader)
    reset_embedding_models()
    assert get_embedding_model("m", loader=loader) is not first


# --------------------------------------------------------------------------- #
# Safe to share between threads
# --------------------------------------------------------------------------- #
def test_encode_passes_arguments_and_results_straight_through():
    fresh()
    model = get_embedding_model("m", loader=loader)
    assert model.encode(["q"], batch_size=32, normalize_embeddings=True) == (
        "encoded", ["q"], {"batch_size": 32, "normalize_embeddings": True})


def test_other_attributes_reach_the_real_model():
    fresh()
    assert get_embedding_model("m", loader=loader).get_sentence_embedding_dimension() == 1024


def test_two_threads_never_encode_at_the_same_time():
    """The fast tokenizers raise 'Already borrowed' if they do."""
    fresh()
    inner = FakeModel("m", encode_seconds=0.03)
    shared = get_embedding_model("m", loader=lambda name: inner)

    threads = [threading.Thread(target=lambda: [shared.encode(["x"]) for _ in range(5)])
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert inner.max_running == 1


def test_an_unshared_model_would_overlap_so_the_test_above_means_something():
    inner = FakeModel("m", encode_seconds=0.03)
    threads = [threading.Thread(target=lambda: [inner.encode(["x"]) for _ in range(5)])
               for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert inner.max_running > 1


def test_encode_called_from_inside_an_encode_does_not_deadlock():
    """The lock is re-entrant, so a model that calls back into the shared one cannot hang."""
    fresh()
    holder = {}

    class Nested(FakeModel):
        def encode(self, texts, **kwargs):
            if texts == ["outer"]:
                return holder["shared"].encode(["inner"])
            return "inner-result"

    holder["shared"] = get_embedding_model("m", loader=lambda name: Nested(name))
    out = []
    worker = threading.Thread(target=lambda: out.append(holder["shared"].encode(["outer"])))
    worker.start()
    worker.join(timeout=3)

    assert not worker.is_alive(), "encode inside encode deadlocked"
    assert out == ["inner-result"]


# --------------------------------------------------------------------------- #
# The bug itself
# --------------------------------------------------------------------------- #
def build_real_store_and_matcher(fake):
    """The real vector store and the real semantic matcher, with only the weights faked."""
    from utils.extractors import IntelligentTextMatcher
    from utils.postgres_vectorstore_gemini import PostgresVectorStoreGemini

    # Whoever asks first causes the (fake) load; later callers must get that same object.
    get_embedding_model(DEFAULT_MODEL_NAME, loader=lambda name: fake)

    original = PostgresVectorStoreGemini._test_connection
    PostgresVectorStoreGemini._test_connection = lambda self: None      # no database here
    try:
        store = PostgresVectorStoreGemini()
    finally:
        PostgresVectorStoreGemini._test_connection = original
    return store, IntelligentTextMatcher()


def test_the_vector_store_and_the_matcher_share_one_model():
    fresh()
    fake = FakeModel(DEFAULT_MODEL_NAME)
    store, matcher = build_real_store_and_matcher(fake)

    assert store.model is matcher.model
    assert FakeModel.built == 1            # not two, which is what used to happen


def test_the_matcher_still_embeds_through_the_shared_model():
    """Sharing must not change what the matcher does: it still encodes with the e5 query prefix."""
    import numpy

    class Recording(FakeModel):
        def __init__(self, name):
            super().__init__(name)
            self.seen = []

        def encode(self, texts, **kwargs):
            self.seen.append(texts)
            return [numpy.ones(4)]

    fresh()
    fake = Recording(DEFAULT_MODEL_NAME)
    _, matcher = build_real_store_and_matcher(fake)

    vector = matcher._get_embedding("The system shall log every alarm.")

    assert vector.shape == (4,)
    assert len(fake.seen) == 1 and fake.seen[0][0].startswith("query: ")


def test_importing_the_vector_store_does_not_load_the_model_stack():
    """It used to import sentence_transformers (and torch) at the top of the module."""
    code = ("import os, sys; os.environ.setdefault('POSTGRES_PASSWORD', 'x'); "
            "import utils.postgres_vectorstore_gemini; "
            "heavy = [m for m in ('torch', 'sentence_transformers', 'transformers') if m in sys.modules]; "
            "print(','.join(heavy)); sys.exit(1 if heavy else 0)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert result.returncode == 0, f"importing the vector store loaded: {result.stdout.strip() or result.stderr[-300:]}"


def test_nothing_else_constructs_a_model_directly():
    """
    The duplicate load came from each module building its own SentenceTransformer. Any new
    code that does the same brings the bug back, so look for it: the one place allowed to
    construct the model is utils/embedding_model.py.
    """
    import re
    pattern = re.compile(r"SentenceTransformer\s*\(")
    offenders = []
    for folder in ("utils", "app", "api", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.name == "embedding_model.py":
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                code = line.split("#", 1)[0]
                if pattern.search(code):
                    offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    for entry in ROOT.glob("*.py"):
        if pattern.search(entry.read_text(encoding="utf-8", errors="replace")):
            offenders.append(entry.name)
    assert not offenders, "construct the model with get_embedding_model(), not directly:\n  " + "\n  ".join(offenders)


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
    reset_embedding_models()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

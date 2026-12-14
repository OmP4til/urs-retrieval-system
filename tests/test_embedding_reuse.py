"""
Tests for how the vector store and the master database avoid needless embedding.

Embedding is the slow step (tens of milliseconds a text on a CPU), so these pin down the ways
it is skipped or shared, and that the answers are the same either way. No model, no database:
both are replaced by small fakes.

    python tests/test_embedding_reuse.py
"""

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import postgres_vectorstore_gemini as store_module
from utils.postgres_vectorstore_gemini import PostgresVectorStoreGemini
from utils.similarity import calibrate_from_distance, normalise_for_embedding


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeModel:
    """Returns a recognisable vector per text, and remembers every call."""

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return np.array([[float(len(t)), float(sum(map(ord, t)) % 97)] for t in texts], dtype=np.float32)


class FakeCursor:
    def __init__(self, known=None, rows=None):
        self.known = known or {}          # requirement text -> stored vector literal
        self.rows = rows or []            # what a search returns
        self.executed = []

    def execute(self, sql, params=None):
        self.executed.append((" ".join(sql.split()), params))

    def fetchall(self):
        sql, params = self.executed[-1]
        if sql.startswith("SELECT DISTINCT ON (requirement)"):
            return [(t, self.known[t]) for t in params[0] if t in self.known]
        return self.rows

    def close(self):
        pass


def make_store(model=None):
    store = PostgresVectorStoreGemini.__new__(PostgresVectorStoreGemini)     # skip the connection
    store.model = model or FakeModel()
    store.connection_params = {}
    return store


def expected_vector(model_text):
    t = "query: " + normalise_for_embedding(model_text)
    return "[%s,%s]" % (float(len(t)), float(sum(map(ord, t)) % 97))


# --------------------------------------------------------------------------- #
# Embedding when storing
# --------------------------------------------------------------------------- #
def test_new_texts_go_through_the_model_in_one_batch_not_one_call_each():
    store = make_store()
    vectors = store._embed_texts(FakeCursor(), ["alpha", "beta", "gamma"])
    assert len(store.model.calls) == 1
    texts, kwargs = store.model.calls[0]
    assert texts == ["query: " + normalise_for_embedding(t) for t in ("alpha", "beta", "gamma")]
    assert kwargs["batch_size"] == PostgresVectorStoreGemini.EMBED_BATCH_SIZE
    assert vectors == [expected_vector(t) for t in ("alpha", "beta", "gamma")]


def test_a_text_already_stored_reuses_its_vector_and_is_not_embedded():
    store = make_store()
    cursor = FakeCursor(known={"beta": "[9.0,9.0]"})
    vectors = store._embed_texts(cursor, ["alpha", "beta", "gamma"])
    assert vectors[1] == "[9.0,9.0]"
    embedded = store.model.calls[0][0]
    assert len(embedded) == 2 and not any("beta" in t for t in embedded)
    assert store.last_embed_stats == {'texts': 3, 'reused': 1, 'embedded': 2}


def test_the_same_text_twice_is_embedded_once_and_both_positions_get_the_vector():
    store = make_store()
    vectors = store._embed_texts(FakeCursor(), ["alpha", "beta", "alpha"])
    assert len(store.model.calls[0][0]) == 2
    assert vectors[0] == vectors[2] != vectors[1]


def test_when_everything_is_known_the_model_is_not_called_at_all():
    store = make_store()
    vectors = store._embed_texts(FakeCursor(known={"a": "[1.0,1.0]", "b": "[2.0,2.0]"}), ["b", "a"])
    assert vectors == ["[2.0,2.0]", "[1.0,1.0]"] and store.model.calls == []


def test_nothing_to_embed_is_a_no_op():
    store = make_store()
    cursor = FakeCursor()
    assert store._embed_texts(cursor, []) == [] and store.model.calls == [] and cursor.executed == []


def test_the_vector_literal_is_what_pgvector_reads():
    assert PostgresVectorStoreGemini._vector_literal(np.array([0.5, -1.0, 2.0], dtype=np.float32)) == "[0.5,-1.0,2.0]"


# --------------------------------------------------------------------------- #
# Searching with vectors that are already known
# --------------------------------------------------------------------------- #
class FakeConnection:
    opened = []

    def __init__(self, cursor):
        self._cursor = cursor
        self.closed = False
        FakeConnection.opened.append(self)

    def cursor(self):
        return self._cursor

    def rollback(self):
        pass

    def close(self):
        self.closed = True


def search_row(name, distance, document="Other.docx"):
    # requirement, metadata, document_name, comments, matched_document_name, extraction_type,
    # created_at, distance - the order of _SEARCH_COLUMNS then the distance
    return (name, {}, document, None, None, "x", None, distance)


def with_fake_connection(cursor, work):
    FakeConnection.opened = []
    original = store_module.psycopg2.connect
    store_module.psycopg2.connect = lambda **kw: FakeConnection(cursor)
    try:
        return work()
    finally:
        store_module.psycopg2.connect = original


def test_many_vectors_are_searched_over_one_connection():
    cursor = FakeCursor(rows=[search_row("near", 0.01)])
    store = make_store()
    results = with_fake_connection(cursor, lambda: store.search_by_vectors(
        [np.array([1.0, 0.0], dtype=np.float32)] * 5, top_k=3, threshold=0.0, exclude_document="New.docx"))
    assert len(FakeConnection.opened) == 1 and FakeConnection.opened[0].closed
    assert len(results) == 5 and all(len(r) == 1 for r in results)
    assert store.model.calls == []                                   # nothing embedded
    searches = [e for e in cursor.executed if e[0].startswith("SELECT")]
    assert len(searches) == 5
    assert sum(1 for e in cursor.executed if "hnsw.ef_search" in e[0]) == 1      # set once, not per search


def test_a_search_never_fetches_the_stored_vectors_or_counts_the_table():
    cursor = FakeCursor()
    with_fake_connection(cursor, lambda: make_store().search_by_vectors([[0.1, 0.2]], 3, 0.0))
    sql = next(e[0] for e in cursor.executed if e[0].startswith("SELECT"))
    select_list = sql.split(" FROM ")[0]
    assert "embedding," not in select_list and "COUNT" not in sql.upper()
    assert not any("COUNT" in e[0].upper() for e in cursor.executed)


def test_the_document_being_matched_is_excluded_in_sql():
    cursor = FakeCursor()
    with_fake_connection(cursor, lambda: make_store().search_by_vectors([[0.1, 0.2]], 3, 0.0, "New.docx"))
    sql, params = next(e for e in cursor.executed if e[0].startswith("SELECT"))
    assert "document_name IS DISTINCT FROM %s" in sql and "New.docx" in params


def test_results_are_best_first_cut_to_top_k_and_above_the_threshold():
    rows = [search_row("c", 0.40), search_row("a", 0.01), search_row("b", 0.10), search_row("d", 0.05)]
    results = with_fake_connection(FakeCursor(rows=rows), lambda: make_store().search_by_vectors(
        [[0.1, 0.2]], top_k=2, threshold=0.0))[0]
    assert [r["requirement"] for r in results] == ["a", "d"]
    assert results[0]["similarity_score"] == calibrate_from_distance(0.01)
    strict = with_fake_connection(FakeCursor(rows=rows), lambda: make_store().search_by_vectors(
        [[0.1, 0.2]], top_k=5, threshold=calibrate_from_distance(0.10)))[0]
    assert [r["requirement"] for r in strict] == ["a", "d", "b"]


def test_a_text_search_embeds_the_text_once_then_searches():
    store = make_store()
    cursor = FakeCursor(rows=[search_row("near", 0.01)])
    results = with_fake_connection(cursor, lambda: store.search_similar_requirements("find me", top_k=2, threshold=0.0))
    assert [r["requirement"] for r in results] == ["near"]
    assert len(store.model.calls) == 1
    assert store.model.calls[0][0] == ["query: " + normalise_for_embedding("find me")]


def test_stored_vectors_are_read_back_as_arrays():
    class VectorCursor(FakeCursor):
        def fetchall(self):
            return [(7, "[0.5,-1.5,2.0]")]

    store = make_store()
    got = with_fake_connection(VectorCursor(), lambda: store.get_embeddings([7, 8]))
    assert list(got) == [7] and got[7].dtype == np.float32 and got[7].tolist() == [0.5, -1.5, 2.0]
    assert store.get_embeddings([]) == {}


# --------------------------------------------------------------------------- #
# The master database scoring from vectors
# --------------------------------------------------------------------------- #
def make_master(vectors, texts=None):
    import pandas as pd
    from utils.master_database import MasterDatabase

    texts = texts or [f"master requirement {i}" for i in range(len(vectors))]
    master = MasterDatabase.__new__(MasterDatabase)
    master.df = pd.DataFrame({"requirement": texts, "response": [f"response {i}" for i in range(len(texts))],
                              "deviation_id": [f"DEV-{i}" for i in range(len(texts))]})
    master._exact_index = None
    master._matrix = np.array(vectors, dtype=np.float32)
    master._matrix /= np.linalg.norm(master._matrix, axis=1, keepdims=True)
    master._matrix_failed = False

    class Matcher:
        """Fails the test if it is asked to embed anything."""
        scored = []

        def _get_embedding(self, text):
            raise AssertionError("the matcher was asked to embed " + repr(text))

        def similarity_from_vectors(self, text1, text2, emb1, emb2):
            self.scored.append(text2)
            return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2)))

    master.semantic_matcher = Matcher()
    master.semantic_matcher.scored = []
    return master


def test_a_known_vector_finds_the_nearest_master_row_without_embedding_anything():
    master = make_master([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]])
    match = master.search_requirement("a new wording", threshold=0.5, embedding=np.array([1.0, 0.05, 0.0]))
    assert match["deviation_id"] == "DEV-0" and match["match_type"] == "semantic"
    assert match["similarity"] > 0.99


def test_a_known_vector_below_the_threshold_is_no_match():
    master = make_master([[1, 0, 0], [0, 1, 0]])
    assert master.search_requirement("something else", threshold=0.95, embedding=np.array([0.0, 0.0, 1.0])) is None


def test_candidates_are_scored_from_the_matrix_rows_not_re_embedded():
    master = make_master([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    master.search_requirement("x", threshold=0.0, embedding=np.array([1.0, 0.0, 0.0]))
    assert sorted(master.semantic_matcher.scored) == sorted(master.df["requirement"].tolist())


def test_an_exact_match_ignores_case_and_never_reaches_the_matcher():
    master = make_master([[1, 0], [0, 1]], texts=["The Vessel Shall Be Closed", "other"])
    match = master.search_requirement("the vessel shall be closed", threshold=0.5)
    assert match["match_type"] == "exact" and match["similarity"] == 1.0 and match["deviation_id"] == "DEV-0"


def test_when_a_text_appears_twice_the_first_row_is_the_exact_match():
    master = make_master([[1, 0], [0, 1]], texts=["same", "SAME"])
    assert master.search_requirement("Same")["deviation_id"] == "DEV-0"


def test_the_exact_index_is_dropped_when_the_workbook_is_reloaded():
    master = make_master([[1, 0]], texts=["first"])
    assert master.search_requirement("first")["deviation_id"] == "DEV-0"
    assert master._exact_index is not None
    master.df = master.df.assign(requirement=["renamed"])
    master._exact_index = None                       # what _load_database does
    assert master.search_requirement("first", threshold=2.0, embedding=np.array([0.0, 1.0])) is None
    assert master.search_requirement("renamed")["deviation_id"] == "DEV-0"


def test_a_master_row_a_reviewer_rejected_is_never_returned_for_that_requirement():
    from utils.feedback import requirement_key
    master = make_master([[1, 0, 0], [0.9, 0.1, 0]], texts=["Master A", "Master B"])
    wrong = {requirement_key("Master A")}
    # Without the exclusion the identical wording is the exact match.
    assert master.search_requirement("master a", threshold=0.0)["deviation_id"] == "DEV-0"
    # With it, the exact match is skipped and the next row is scored instead.
    match = master.search_requirement("master a", threshold=0.0, embedding=np.array([1.0, 0.0, 0.0]),
                                      exclude_keys=wrong)
    assert match["deviation_id"] == "DEV-1" and match["match_type"] == "semantic"
    assert "Master A" not in master.semantic_matcher.scored
    # And a semantic candidate is skipped the same way.
    assert master.search_requirement("something near", threshold=0.0, embedding=np.array([1.0, 0.0, 0.0]),
                                     exclude_keys={requirement_key("Master B"), requirement_key("Master A")}) is None


# --------------------------------------------------------------------------- #
# The score itself is unchanged
# --------------------------------------------------------------------------- #
def make_text_matcher():
    from utils.extractors import IntelligentTextMatcher

    matcher = IntelligentTextMatcher.__new__(IntelligentTextMatcher)       # skip loading the model
    matcher.model = FakeModel()
    matcher._cache = {}
    matcher._meaning_validators = matcher._load_meaning_validators()
    matcher._terminology_mappings = matcher._load_domain_terminology()
    return matcher


def test_scoring_from_vectors_equals_scoring_from_text():
    matcher = make_text_matcher()
    pairs = [("the system shall print a report", "the system shall print a report"),
             ("manual operation required", "automatic operation required"),
             ("the vessel is metallic", "the vessel is non-metallic"),
             ("a completely different sentence about cleaning", "access control for operators")]
    for a, b in pairs:
        from_text = matcher.calculate_semantic_similarity(a, b)
        from_vectors = matcher.similarity_from_vectors(a, b, matcher._get_embedding(a), matcher._get_embedding(b))
        assert from_text == from_vectors, (a, b, from_text, from_vectors)


def test_the_meaning_checks_still_apply_when_scoring_from_vectors():
    matcher = make_text_matcher()
    same = np.array([1.0, 0.2], dtype=np.float32)
    plain = matcher.similarity_from_vectors("the valve is manual", "the valve is manual", same, same)
    opposite = matcher.similarity_from_vectors("the valve is manual", "the valve is automatic", same, same)
    assert opposite < plain                          # identical vectors, but "manual" vs "automatic"


def test_requirements_that_differ_only_in_a_decimal_point_are_not_duplicates():
    key = PostgresVectorStoreGemini._requirement_key
    # Both can be in one document ("1.5 bar" for one test, "15 bar" for another). Treating them
    # as the same requirement stored the first and silently dropped the second.
    assert key("The design pressure shall be 1.5 bar.") != key("The design pressure shall be 15 bar.")
    assert key("Flow 2,5 L/min") != key("Flow 25 L/min")
    # What really is a duplicate still folds together.
    assert key("The  Vessel shall be CLOSED.") == key("the vessel shall be closed")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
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

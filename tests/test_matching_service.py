"""
Tests for utils/matching_service.py and utils/comment_format.py.

These read and assert only - no models, no database, no files. The master
database and vector store are replaced by small fakes, which is exactly what
the service's dependency injection is for.

Run directly (no pytest needed):

    python tests/test_matching_service.py

or with pytest, which collects the same functions.
"""

import json
import sys
from pathlib import Path

# Resolve the project root from this file so the tests run from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from utils.comment_format import extract_clean_comments, format_comments_inline
from utils.matching_service import (
    LAYER_HISTORICAL, LAYER_MASTER, LAYER_NONE,
    count_other_documents_requirements, match_requirements, score_for_display,
)

MASTER_T, SEARCH_T, HIST_T = 0.58, 0.30, 0.60


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeMaster:
    """Answers from a {requirement text: match dict} table."""

    def __init__(self, answers=None, raises_for=()):
        self.answers = answers or {}
        self.raises_for = set(raises_for)
        self.calls = []

    def search_requirement(self, text, threshold=None, embedding=None, exclude_keys=None):
        self.calls.append((text, threshold))
        if text in self.raises_for:
            raise RuntimeError("master exploded")
        return self.answers.get(text)


class FakeStore:
    """Answers from a {query text: [result, ...]} table."""

    def __init__(self, answers=None, raises_for=(), documents=()):
        self.answers = answers or {}
        self.raises_for = set(raises_for)
        self.documents = list(documents)
        self.calls = []

    def search_similar_requirements(self, query, top_k, threshold, exclude_document):
        self.calls.append(dict(query=query, top_k=top_k, threshold=threshold,
                               exclude_document=exclude_document))
        if query in self.raises_for:
            raise RuntimeError("db exploded")
        return self.answers.get(query, [])

    def get_all_documents(self):
        return self.documents


def master_hit(requirement="master wording", response="agreed response",
               similarity=0.7, deviation_id="DEV-1", match_type="semantic"):
    return {'requirement': requirement, 'response': response,
            'similarity': similarity, 'deviation_id': deviation_id,
            'match_type': match_type}


def hist_hit(score, requirement="old wording", document="Old.docx", comments=None):
    return {'requirement': requirement, 'document_name': document,
            'similarity_score': score, 'comments': comments}


def reqs(*texts):
    return [{'text': t, 'category': 'cat', 'priority': 'high'} for t in texts]


def run(requirements, master=None, store=None, name="New.docx", **kw):
    kw.setdefault('master_threshold', MASTER_T)
    kw.setdefault('search_threshold', SEARCH_T)
    kw.setdefault('historical_threshold', HIST_T)
    return match_requirements(requirements, name, master_db=master,
                              vectorstore=store, **kw)


# --------------------------------------------------------------------------- #
# Layer routing
# --------------------------------------------------------------------------- #
def test_master_match_goes_to_deviation_list():
    master = FakeMaster({'A': master_hit()})
    report = run(reqs('A'), master, FakeStore())
    assert [r.requirement for r in report.deviation] == ['A']
    row = report.deviation[0]
    assert row.layer == LAYER_MASTER and row.accepted
    assert row.comments == 'agreed response'
    assert row.deviation_id == 'DEV-1'
    assert row.match_source == 'Master DB (DEV-1)'


def test_master_match_is_never_searched_in_history():
    """Layer 1 wins outright - the requirement must not reach Layer 2."""
    master = FakeMaster({'A': master_hit()})
    store = FakeStore({'A': [hist_hit(0.9)], 'B': [hist_hit(0.9)]})
    run(reqs('A', 'B'), master, store)
    assert [c['query'] for c in store.calls] == ['B']


def test_historical_match_above_threshold():
    store = FakeStore({'A': [hist_hit(0.82, 'old A', 'Old.docx')]})
    report = run(reqs('A'), FakeMaster(), store)
    assert [r.requirement for r in report.historical] == ['A']
    row = report.historical[0]
    assert row.layer == LAYER_HISTORICAL and row.accepted
    assert row.matched_requirement == 'old A'
    assert row.match_source == 'Old.docx'
    assert row.match_type == 'semantic'


def test_weak_candidate_goes_to_no_match_but_keeps_its_candidate():
    store = FakeStore({'A': [hist_hit(0.45)]})
    report = run(reqs('A'), FakeMaster(), store)
    assert report.historical == [] and len(report.no_match) == 1
    row = report.no_match[0]
    assert row.layer == LAYER_HISTORICAL and not row.accepted
    assert row.similarity == 0.45


def test_no_candidate_at_all_is_no_match():
    report = run(reqs('A'), FakeMaster(), FakeStore())
    row = report.no_match[0]
    assert row.layer == LAYER_NONE and not row.accepted and row.similarity == 0.0


def test_best_of_several_candidates_wins_and_first_wins_ties():
    store = FakeStore({'A': [hist_hit(0.70, 'first'), hist_hit(0.90, 'best'),
                             hist_hit(0.90, 'tie')]})
    row = run(reqs('A'), FakeMaster(), store).rows[0]
    assert row.matched_requirement == 'best'


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
def test_historical_threshold_is_judged_on_the_rounded_score():
    """0.597 is displayed as 0.60, so it counts at a 0.60 threshold."""
    assert score_for_display(0.597) == 0.60
    report = run(reqs('hi', 'lo'), FakeMaster(),
                 FakeStore({'hi': [hist_hit(0.597)], 'lo': [hist_hit(0.594)]}))
    assert [r.requirement for r in report.historical] == ['hi']
    assert [r.requirement for r in report.no_match] == ['lo']


def test_thresholds_are_forwarded_to_the_dependencies():
    master, store = FakeMaster(), FakeStore()
    run(reqs('A'), master, store, name='Doc.docx', top_k=5)
    assert master.calls == [('A', MASTER_T)]
    assert store.calls == [dict(query='A', top_k=5, threshold=SEARCH_T,
                                exclude_document='Doc.docx')]


def test_thresholds_default_to_config():
    master, store = FakeMaster(), FakeStore()
    match_requirements(reqs('A'), 'Doc.docx', master_db=master, vectorstore=store)
    assert master.calls == [('A', config.MASTER_DB_THRESHOLD)]
    assert store.calls[0]['threshold'] == config.POSTGRES_SEARCH_THRESHOLD


# --------------------------------------------------------------------------- #
# Partitioning and robustness
# --------------------------------------------------------------------------- #
def test_every_requirement_lands_in_exactly_one_table():
    master = FakeMaster({'M': master_hit()}, raises_for={'E1'})
    store = FakeStore({'H': [hist_hit(0.9)], 'W': [hist_hit(0.4)]}, raises_for={'E2'})
    report = run(reqs('M', 'H', 'W', 'N', 'E1', 'E2'), master, store)

    assert report.total == 6
    seen = [r.requirement for r in report.deviation + report.historical + report.no_match]
    assert sorted(seen) == sorted(['M', 'H', 'W', 'N', 'E1', 'E2'])
    counts = report.counts()
    assert counts['deviation'] + counts['historical'] + counts['no_match'] == counts['total']
    assert counts == {'total': 6, 'deviation': 1, 'historical': 1, 'no_match': 4}


def test_a_failing_search_becomes_an_error_row_and_the_run_continues():
    store = FakeStore({'B': [hist_hit(0.9)]}, raises_for={'A'})
    report = run(reqs('A', 'B'), FakeMaster(), store)
    assert [r.requirement for r in report.historical] == ['B']
    failed = report.no_match[0]
    assert failed.requirement == 'A' and 'db exploded' in failed.error


def test_a_failing_master_lookup_becomes_an_error_row():
    report = run(reqs('A'), FakeMaster(raises_for={'A'}), FakeStore())
    assert 'master exploded' in report.no_match[0].error
    assert report.deviation == []


def test_missing_layers_are_skipped():
    report = run(reqs('A', 'B'), master=None, store=None)
    assert report.counts() == {'total': 2, 'deviation': 0, 'historical': 0, 'no_match': 2}


def test_empty_input():
    report = run([], FakeMaster(), FakeStore())
    assert report.counts() == {'total': 0, 'deviation': 0, 'historical': 0, 'no_match': 0}


def test_category_and_priority_are_carried_through_with_defaults():
    report = run([{'text': 'A', 'category': 'safety', 'priority': 'critical'},
                  {'text': 'B'}], FakeMaster(), FakeStore())
    assert (report.rows[0].category, report.rows[0].priority) == ('safety', 'critical')
    assert (report.rows[1].category, report.rows[1].priority) == ('Unknown', 'Unknown')


def test_progress_reports_both_stages():
    events = []
    run(reqs('A', 'B', 'C'), FakeMaster({'A': master_hit()}), FakeStore(),
        progress=lambda stage, done, total: events.append((stage, done, total)))
    assert events == [('master', 1, 3), ('master', 2, 3), ('master', 3, 3),
                      ('historical', 1, 2), ('historical', 2, 2)]


# --------------------------------------------------------------------------- #
# Comments on historical matches
# --------------------------------------------------------------------------- #
def test_historical_comments_come_from_the_matched_row():
    comments = json.dumps({'count': 1, 'comments': [
        {'comment_text': 'We comply', 'author': 'Asha', 'comment_type': 'response'}]})
    store = FakeStore({'A': [hist_hit(0.9, comments=comments)]})
    assert run(reqs('A'), FakeMaster(), store).historical[0].comments == '[Asha] We comply'


def test_historical_match_without_comments_says_so():
    store = FakeStore({'A': [hist_hit(0.9, comments=None)]})
    assert run(reqs('A'), FakeMaster(), store).historical[0].comments == 'No comments'


# --------------------------------------------------------------------------- #
# Output shapes
# --------------------------------------------------------------------------- #
DISPLAY_KEYS = {'URS Requirement', 'Category', 'Priority', 'Matched Requirement',
                'Match Source', 'Historical Comments', 'Similarity Score',
                'Has Match', 'Match Type'}


def test_display_dicts_keep_the_legacy_column_names():
    master = FakeMaster({'M': master_hit(similarity=0.7)}, raises_for={'E'})
    store = FakeStore({'H': [hist_hit(0.8)]})
    by_name = {r.requirement: r.to_display_dict()
               for r in run(reqs('M', 'H', 'N', 'E'), master, store).rows}

    for row in by_name.values():
        assert set(row) == DISPLAY_KEYS
    assert by_name['M']['Has Match'] == 'Yes - Master DB'
    assert by_name['M']['Similarity Score'] == '0.70'
    assert by_name['H']['Has Match'] == 'Yes - PostgreSQL'
    assert by_name['N']['Has Match'] == 'No'
    assert by_name['N']['Matched Requirement'] == 'No historical match found'
    assert by_name['E']['Has Match'] == 'Error'
    assert by_name['E']['Matched Requirement'].startswith('Search error')


def test_report_is_json_serialisable():
    report = run(reqs('M', 'H'), FakeMaster({'M': master_hit()}),
                 FakeStore({'H': [hist_hit(0.9)]}))
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload['counts'] == {'total': 2, 'deviation': 1, 'historical': 1, 'no_match': 0}
    assert payload['deviation'][0]['requirement'] == 'M'


def test_count_other_documents_requirements():
    store = FakeStore(documents=[
        {'filename': 'New.docx', 'requirement_count': 331},
        {'filename': 'A.docx', 'requirement_count': 74},
        {'filename': 'B.docx', 'requirement_count': 144},
    ])
    assert count_other_documents_requirements(store, 'New.docx') == 218


# --------------------------------------------------------------------------- #
# Comment formatting
# --------------------------------------------------------------------------- #
def test_structured_comments():
    data = json.dumps({'count': 2, 'comments': [
        {'comment_text': 'one', 'author': 'A', 'comment_type': 'response'},
        {'text': 'two'}]})
    assert extract_clean_comments(data) == [
        {'text': 'one', 'author': 'A', 'type': 'response'},
        {'text': 'two', 'author': 'Unknown', 'type': 'response'}]


def test_list_and_single_dict_and_plain_strings():
    assert extract_clean_comments([{'comment_text': 'x', 'author': 'B'}, 'plain']) == [
        {'text': 'x', 'author': 'B', 'type': 'response'},
        {'text': 'plain', 'author': 'Unknown'}]
    assert extract_clean_comments({'text': 'solo', 'author': 'C'}) == [
        {'text': 'solo', 'author': 'C'}]


def test_python_repr_strings_fall_back_to_regex():
    """The legacy save path stored str(list_of_dicts), which is not JSON."""
    legacy = "[{\"comment_text\": \"from repr\", \"author\": \"D\"}, {'junk'"
    assert extract_clean_comments(legacy) == [{'text': 'from repr', 'author': 'D'}]


def test_empty_comment_data():
    assert extract_clean_comments(None) == []
    assert extract_clean_comments('') == []
    assert extract_clean_comments([]) == []


def test_inline_format_limits_and_counts_the_rest():
    data = [{'comment_text': f'c{i}', 'author': 'A'} for i in range(5)]
    assert format_comments_inline(data) == '[A] c0 | [A] c1 | [A] c2 ... (+2 more)'
    assert format_comments_inline(data, limit=5) == ' | '.join(f'[A] c{i}' for i in range(5))


def test_inline_format_empty_cases():
    assert format_comments_inline(None) == ''
    assert format_comments_inline('') == ''
    assert format_comments_inline(json.dumps({'count': 0, 'comments': []})) == 'No comments'


# --------------------------------------------------------------------------- #
# Matching with vectors that are already known (a stored document's own)
# --------------------------------------------------------------------------- #
class VectorMaster(FakeMaster):
    """A master database that takes the requirement's vector, like the real one."""

    def search_requirement(self, text, threshold=None, embedding=None):
        self.calls.append((text, threshold, embedding))
        return self.answers.get(text)


class VectorStore(FakeStore):
    """A store that can search for many vectors at once, like the real one."""

    def __init__(self, by_vector=None, **kw):
        super().__init__(**kw)
        self.by_vector = by_vector or {}
        self.batches = []
        self.batch_raises = False

    def search_by_vectors(self, vectors, top_k, threshold, exclude_document):
        self.batches.append(dict(vectors=list(vectors), top_k=top_k, threshold=threshold,
                                 exclude_document=exclude_document))
        if self.batch_raises:
            raise RuntimeError("connection refused")
        return [self.by_vector.get(v, []) for v in vectors]


def with_ids(*texts):
    return [{'id': 100 + i, 'text': t, 'category': 'cat', 'priority': 'high'}
            for i, t in enumerate(texts)]


def test_known_vectors_reach_the_master_database():
    master = VectorMaster({'A': master_hit()})
    run(with_ids('A', 'B'), master, None, embeddings={100: 'vec-a', 101: 'vec-b'})
    assert [(c[0], c[2]) for c in master.calls] == [('A', 'vec-a'), ('B', 'vec-b')]


def test_known_vectors_search_the_history_in_one_batch_and_embed_nothing():
    store = VectorStore(by_vector={'vec-b': [hist_hit(0.9, 'old B')]})
    report = run(with_ids('A', 'B'), None, store, name="New.docx",
                 embeddings={100: 'vec-a', 101: 'vec-b'})
    assert len(store.batches) == 1 and store.calls == []          # one call, no per-text search
    assert store.batches[0]['vectors'] == ['vec-a', 'vec-b']      # in requirement order
    assert (store.batches[0]['top_k'], store.batches[0]['threshold'],
            store.batches[0]['exclude_document']) == (3, SEARCH_T, 'New.docx')
    assert [r.matched_requirement for r in report.rows] == ['', 'old B']
    assert report.rows[1].layer == LAYER_HISTORICAL and report.rows[0].layer == LAYER_NONE


def test_only_what_the_master_left_unanswered_is_searched_in_the_batch():
    master = VectorMaster({'A': master_hit()})
    store = VectorStore()
    run(with_ids('A', 'B'), master, store, embeddings={100: 'vec-a', 101: 'vec-b'})
    assert store.batches[0]['vectors'] == ['vec-b']


def test_batched_and_one_by_one_searches_give_the_same_report():
    answers = {'A': [hist_hit(0.9, 'old A'), hist_hit(0.5, 'weaker')], 'B': [hist_hit(0.2)]}
    one_by_one = run(with_ids('A', 'B', 'C'), None, FakeStore(answers))
    batched = run(with_ids('A', 'B', 'C'), None,
                  VectorStore(by_vector={'va': answers['A'], 'vb': answers['B']}),
                  embeddings={100: 'va', 101: 'vb', 102: 'vc'})
    assert batched.to_dict() == one_by_one.to_dict()


def test_a_failed_batch_falls_back_to_one_search_per_requirement():
    store = VectorStore(answers={'A': [hist_hit(0.9, 'old A')]}, raises_for={'B'})
    store.batch_raises = True
    report = run(with_ids('A', 'B'), None, store, embeddings={100: 'va', 101: 'vb'})
    assert report.rows[0].matched_requirement == 'old A'          # the fallback answered it
    assert report.rows[1].error == 'db exploded'                  # and B's failure stays on B
    assert len(store.calls) == 2


def test_a_requirement_without_a_known_vector_uses_the_slow_path_for_everything():
    store = VectorStore(answers={'A': [hist_hit(0.9, 'old A')], 'B': [hist_hit(0.8, 'old B')]})
    report = run(with_ids('A', 'B'), None, store, embeddings={100: 'va'})     # no vector for B
    assert store.batches == [] and len(store.calls) == 2
    assert [r.matched_requirement for r in report.rows] == ['old A', 'old B']


def test_without_vectors_nothing_changes():
    master = VectorMaster({'A': master_hit()})
    store = VectorStore(answers={'B': [hist_hit(0.9, 'old B')]})
    report = run(with_ids('A', 'B'), master, store)
    assert master.calls[0][2] is None and store.batches == []
    assert [r.layer for r in report.rows] == [LAYER_MASTER, LAYER_HISTORICAL]


def test_a_master_database_without_the_vector_parameter_still_works_without_vectors():
    report = run(with_ids('A'), FakeMaster({'A': master_hit()}), FakeStore())
    assert report.rows[0].layer == LAYER_MASTER


# --------------------------------------------------------------------------- #
# The same customer first
# --------------------------------------------------------------------------- #
class PreferenceStore(FakeStore):
    """Also honours ``only_documents``, over everything it holds."""

    def search_similar_requirements(self, query, top_k, threshold, exclude_document,
                                    only_documents=None):
        found = super().search_similar_requirements(query, top_k, threshold, exclude_document)
        if only_documents is not None:
            found = [r for r in found if r['document_name'] in only_documents]
        return found


def said(text):
    """Comment data as the store keeps it."""
    return json.dumps({'count': 1, 'comments': [{'comment_text': text, 'author': 'Glatt'}]})


def zydus(machine_documents=()):
    return {'customer': 'Zydus', 'machine_types': ['Coater'],
            'customer_documents': ['Zydus.docx'], 'machine_documents': list(machine_documents),
            'customers_by_document': {'Zydus.docx': 'Zydus', 'Cipla.docx': 'Cipla'}}


def both(mine, theirs, comments=said('offered to them')):
    return PreferenceStore({'A': [
        hist_hit(theirs, 'their wording', 'Cipla.docx', comments=said('offered to Cipla')),
        hist_hit(mine, 'our wording', 'Zydus.docx', comments=comments)]})


def preferred(store, master=None, preference=None, **kw):
    return run(reqs('A'), master, store, preference=preference or zydus(),
               preferred_threshold=0.70, **kw)


def test_the_same_customers_good_match_beats_a_better_one_from_another():
    report = preferred(both(0.75, 0.95))
    row = report.rows[0]
    assert row.match_source == 'Zydus.docx' and row.comments == '[Glatt] offered to them'
    assert row.same_customer and row.match_customer == 'Zydus'
    assert report.preference['from_customer'] == 1


def test_a_weak_match_from_the_same_customer_does_not_beat_a_better_one():
    row = preferred(both(0.65, 0.95)).rows[0]
    assert row.match_source == 'Cipla.docx' and row.match_customer == 'Cipla'
    assert not row.same_customer


def test_the_same_customer_comes_first_even_with_nothing_said_about_it():
    row = preferred(both(0.75, 0.95, comments=None)).rows[0]
    assert row.match_source == 'Zydus.docx' and row.comments == 'No comments'


def test_with_nothing_said_about_it_the_master_database_still_answers():
    report = preferred(both(0.75, 0.95, comments=None), FakeMaster({'A': master_hit()}))
    assert report.deviation and not report.historical


def test_of_two_from_the_same_customer_the_commented_one_is_shown():
    store = PreferenceStore({'A': [
        hist_hit(0.9, 'silent', 'Zydus.docx'),
        hist_hit(0.75, 'answered', 'Zydus.docx', comments=said('offered'))]})
    assert preferred(store).rows[0].matched_requirement == 'answered'


def test_what_the_customer_was_told_comes_before_the_master_database():
    master = FakeMaster({'A': master_hit()})
    report = preferred(both(0.75, 0.95), master)
    assert not report.deviation and report.historical[0].match_source == 'Zydus.docx'
    assert master.calls == []


def test_the_master_database_still_comes_before_other_customers():
    report = preferred(both(0.65, 0.95), FakeMaster({'A': master_hit()}))
    assert report.deviation and not report.historical


def test_the_same_kind_of_machine_comes_next():
    store = PreferenceStore({'A': [
        hist_hit(0.95, 'x', 'Cipla.docx', comments=said('c')),
        hist_hit(0.75, 'y', 'Coater.docx', comments=said('d'))]})
    row = preferred(store, preference=zydus(machine_documents=['Coater.docx'])).rows[0]
    assert row.match_source == 'Coater.docx' and row.same_machine and not row.same_customer


def test_a_failing_preference_search_leaves_the_ordinary_match():
    class Broken(PreferenceStore):
        def search_similar_requirements(self, *args, only_documents=None, **kw):
            if only_documents is not None:
                raise RuntimeError("nope")
            return super().search_similar_requirements(*args, **kw)

    store = Broken(both(0.75, 0.95).answers)
    row = preferred(store).rows[0]
    assert row.match_source == 'Cipla.docx' and row.error is None


def test_without_a_profile_the_report_is_as_it_was():
    report = run(reqs('A'), None, both(0.75, 0.95))
    assert report.rows[0].match_source == 'Cipla.docx'
    assert 'preference' not in report.to_dict()


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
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

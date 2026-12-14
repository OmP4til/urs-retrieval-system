"""
Tests for what reviewers' verdicts do (utils/feedback.py and its use in matching).

No model, no database: vectors are tiny and chosen by hand, the store is the in-memory one,
and the master database and library are small fakes.

    python tests/test_feedback.py
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import config
from test_matching_service import FakeStore, hist_hit, master_hit
from utils.feedback import (CORRECT, INCORRECT, CLEARED, FeedbackMemory, InMemoryFeedbackStore,
                            prepare_item, requirement_key, same_facts)
from utils.matching_service import LAYER_HISTORICAL, LAYER_MASTER, LAYER_NONE, match_requirements
from utils.similarity import strip_requirement_id

ALIKE = [1.0, 0.1, 0.0]        # cosine 0.995 with [1, 0, 0]: calibrated 0.98
OTHER = [1.0, 0.5, 0.0]        # cosine 0.894: calibrated 0.58
BASE = [1.0, 0.0, 0.0]


def verdict(kind, requirement="Req A", matched="Old A", layer="historical", vector=BASE, number=1,
            similarity=0.7, source="Old.docx", comments="old comment", deviation_id=None):
    return {"id": number, "verdict": kind, "layer": layer, "similarity": similarity,
            "requirement_text": requirement, "requirement_key": requirement_key(requirement),
            "requirement_vector": vector, "matched_text": matched, "matched_key": requirement_key(matched),
            "match_source": source, "matched_comments": comments, "deviation_id": deviation_id,
            "author": "Asha", "created_at": "2026-12-11T00:00:00+00:00",
            "document_id": 7, "document_name": "Doc.docx", "requirement_id": number}


# --------------------------------------------------------------------------- #
# Keys and the store
# --------------------------------------------------------------------------- #
def test_two_wordings_a_person_would_call_the_same_share_a_key():
    assert requirement_key("The  Vessel shall be CLOSED.") == requirement_key("the vessel shall be closed")
    assert requirement_key("shall be closed") != requirement_key("shall be open")
    assert requirement_key(None) == "" and requirement_key("   ") == ""


def stored(store, kind, requirement="Req A", matched="Old A", requirement_id=1, document_id=7):
    store.record([prepare_item(
        {"verdict": kind, "requirement_id": requirement_id, "layer": "historical",
         "matched_requirement": matched, "similarity": 0.7},
        requirement, BASE, document_id, "Doc.docx", "Asha")])


def test_the_newest_verdict_on_a_pair_is_the_current_one():
    store = InMemoryFeedbackStore()
    stored(store, CORRECT)
    stored(store, INCORRECT)
    current = store.current()
    assert len(current) == 1 and current[0]["verdict"] == INCORRECT


def test_a_withdrawn_verdict_is_not_used_but_the_record_remains():
    store = InMemoryFeedbackStore()
    stored(store, INCORRECT)
    stored(store, CLEARED)
    assert store.current()[0]["verdict"] == CLEARED          # the newest word
    assert len(store.load_memory()) == 0                     # ...which matching ignores


def test_verdicts_on_different_pairs_are_independent():
    store = InMemoryFeedbackStore()
    stored(store, CORRECT, matched="Old A")
    stored(store, INCORRECT, matched="Old B")
    assert {v["matched_text"]: v["verdict"] for v in store.current()} == {"Old A": CORRECT, "Old B": INCORRECT}


def test_a_document_lists_only_its_own_verdicts():
    store = InMemoryFeedbackStore()
    stored(store, CORRECT, document_id=7)
    stored(store, CORRECT, requirement="Other req", requirement_id=50, document_id=9)
    assert [v["requirement_id"] for v in store.current_for_document(7)] == [1]


def test_a_prepared_item_carries_both_keys_and_the_requirement_vector():
    row = prepare_item({"verdict": CORRECT, "requirement_id": 4, "layer": "master",
                        "matched_requirement": "Master Wording.", "deviation_id": "DEV-1",
                        "comments": "agreed", "similarity": 0.7, "match_source": "Master DB (DEV-1)"},
                       "The Requirement", [0.5, 0.5], 7, "Doc.docx", "Asha")
    assert row["requirement_key"] == "therequirement" and row["matched_key"] == "masterwording"
    assert row["requirement_vector"] == [0.5, 0.5] and row["matched_comments"] == "agreed"


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
def memory(*verdicts):
    return FeedbackMemory(verdicts, inherit_similarity=0.90)


def test_the_very_requirement_that_was_confirmed_gets_its_match_back():
    hit = memory(verdict(CORRECT)).confirmed_for(requirement_key("Req A"))
    assert hit.kind == "confirmed" and hit.similarity == 1.0 and hit.verdict["matched_text"] == "Old A"


def test_a_near_identical_requirement_inherits_a_confirmation():
    hit = memory(verdict(CORRECT)).confirmed_for(requirement_key("Req A, reworded"), ALIKE)
    assert hit.kind == "learned" and 0.9 <= hit.similarity <= 1.0 and hit.verdict["matched_text"] == "Old A"


def test_a_merely_related_requirement_does_not_inherit_anything():
    assert memory(verdict(CORRECT)).confirmed_for(requirement_key("Something else"), OTHER) is None


def test_without_a_vector_only_the_same_requirement_is_recognised():
    mem = memory(verdict(CORRECT))
    assert mem.confirmed_for(requirement_key("Req A, reworded"), None) is None
    assert mem.confirmed_for(requirement_key("Req A")) is not None


def test_the_newest_confirmation_for_a_requirement_wins():
    mem = memory(verdict(CORRECT, matched="Old A", number=1), verdict(CORRECT, matched="Old B", number=2))
    assert mem.confirmed_for(requirement_key("Req A")).verdict["matched_text"] == "Old B"


def test_a_requirement_does_not_inherit_a_match_it_was_itself_told_is_wrong():
    mem = memory(verdict(CORRECT, requirement="Req A", matched="Old A", number=1),
                 verdict(INCORRECT, requirement="Req A, reworded", matched="Old A", number=2, vector=ALIKE))
    assert mem.confirmed_for(requirement_key("Req A, reworded"), ALIKE) is None


def test_a_rejected_match_is_excluded_for_that_requirement_only():
    mem = memory(verdict(INCORRECT))
    assert mem.rejected_for(requirement_key("Req A")) == {requirement_key("Old A")}
    assert mem.rejected_for(requirement_key("Unrelated")) == set()


def test_a_rejection_carries_to_a_near_identical_requirement_but_not_a_related_one():
    mem = memory(verdict(INCORRECT))
    assert mem.rejected_for(requirement_key("Req A, reworded"), ALIKE) == {requirement_key("Old A")}
    assert mem.rejected_for(requirement_key("Related"), OTHER) == set()


def test_confirming_the_exact_pair_outranks_a_rejection_inherited_from_a_lookalike():
    mem = memory(verdict(INCORRECT, requirement="Req A, reworded", matched="Old A", number=1, vector=ALIKE),
                 verdict(CORRECT, requirement="Req A", matched="Old A", number=2))
    assert mem.rejected_for(requirement_key("Req A"), BASE) == set()


def test_an_empty_memory_answers_nothing():
    mem = memory()
    assert len(mem) == 0 and mem.confirmed_for("x", BASE) is None and mem.rejected_for("x", BASE) == set()


# --------------------------------------------------------------------------- #
# A verdict never crosses a change of meaning
# --------------------------------------------------------------------------- #
PANEL = "The control panel shall be dust tight and splash proof."


def test_a_negation_stops_a_confirmation_being_inherited():
    mem = memory(verdict(CORRECT, requirement=PANEL))
    same = mem.confirmed_for(requirement_key("x"), ALIKE, "The control panel shall be dust tight and splash proof")
    negated = mem.confirmed_for(requirement_key("y"), ALIKE, "The control panel shall be dust tight and not splash proof.")
    assert same is not None and negated is None


def test_a_different_number_stops_a_verdict_being_inherited():
    mem = memory(verdict(CORRECT, requirement="The bowl capacity shall be 250 L."))
    assert mem.confirmed_for("k", ALIKE, "The bowl capacity shall be 300 L.") is None
    assert mem.confirmed_for("k", ALIKE, "The bowl capacity shall be 250 L") is not None


def test_opposite_words_stop_a_verdict_being_inherited():
    mem = memory(verdict(INCORRECT, requirement="The door shall be locked while running."))
    assert mem.rejected_for("k", ALIKE, "The door shall be unlocked while running.") == set()
    assert mem.rejected_for("k", ALIKE, "The door shall be locked while running.") == {requirement_key("Old A")}


def test_a_non_prefix_or_a_contraction_counts_as_a_negation():
    mem = memory(verdict(CORRECT, requirement="Audit trail shall cover all critical parameters."))
    assert mem.confirmed_for("k", ALIKE, "Audit trail shall cover all non-critical parameters.") is None
    mem = memory(verdict(CORRECT, requirement="The user can edit records."))
    assert mem.confirmed_for("k", ALIKE, "The user can't edit records.") is None


def test_a_different_section_number_does_not_stop_inheritance():
    mem = memory(verdict(CORRECT, requirement="5.4.4.13 - The system shall lock users out after three failed attempts."))
    hit = mem.confirmed_for("k", ALIKE, "8.2.1 - The system shall lock users out after three failed attempts.")
    assert hit is not None and hit.kind == "learned"


def test_the_very_same_requirement_is_not_subject_to_the_guard():
    mem = memory(verdict(CORRECT, requirement=PANEL))
    assert mem.confirmed_for(requirement_key(PANEL), None, PANEL) is not None


def test_matching_passes_the_requirement_text_so_the_guard_applies_in_a_run():
    mem = memory(verdict(CORRECT, requirement=PANEL, matched="Old A"))
    report = run(reqs("The control panel shall be dust tight and not splash proof."), None, FakeStore(), mem,
                 embeddings={10: ALIKE})
    assert report.rows[0].feedback is None                      # not carried over a "not"


# --------------------------------------------------------------------------- #
# The learned accept threshold
# --------------------------------------------------------------------------- #
def labelled(spec):
    """spec: [(score, correct_count, incorrect_count)] -> historical verdicts."""
    out, number = [], 0
    for score, good, bad in spec:
        for _ in range(good):
            number += 1
            out.append(verdict(CORRECT, requirement=f"r{number}", matched=f"m{number}", number=number, similarity=score))
        for _ in range(bad):
            number += 1
            out.append(verdict(INCORRECT, requirement=f"r{number}", matched=f"m{number}", number=number, similarity=score))
    return out


MIXED = [(0.60, 4, 6), (0.65, 6, 4), (0.70, 9, 1), (0.80, 10, 0)]


def test_too_few_verdicts_learn_nothing():
    assert memory(*labelled([(0.65, 5, 5), (0.80, 5, 5)])).learned_threshold(0.60) is None


def test_one_sided_verdicts_learn_nothing():
    assert memory(*labelled([(0.70, 40, 0)])).learned_threshold(0.60) is None


def test_the_lowest_score_that_reviewers_trusted_becomes_the_threshold():
    learned = memory(*labelled(MIXED)).learned_threshold(0.60)
    # 0.60 -> 73% right, 0.65 -> 83%, 0.70 -> 95% (19 of 20): the first to reach the target.
    assert learned["value"] == 0.70 and learned["labels"] == 40
    assert (learned["correct"], learned["incorrect"]) == (29, 11)


def test_a_score_with_too_little_behind_it_is_not_trusted():
    # 100% right at 0.90, but only 4 matches there: below the support needed.
    spec = [(0.60, 4, 12), (0.70, 4, 10), (0.90, 4, 0)]
    learned = memory(*labelled(spec)).learned_threshold(0.60)
    assert learned["value"] == 0.85                                  # nothing qualified: the strictest allowed


def test_the_threshold_never_moves_more_than_the_limits_allow():
    mostly_right = [(0.45, 100, 0), (0.55, 0, 5)]        # right 95.2% of the time from 0.45 up
    assert memory(*labelled(mostly_right)).learned_threshold(0.60)["value"] == 0.50     # at most 0.10 down
    assert config.FEEDBACK_MAX_DROP == 0.10 and config.FEEDBACK_MAX_RISE == 0.25


def test_master_verdicts_do_not_move_the_historical_threshold():
    spec = labelled(MIXED)
    for v in spec:
        v["layer"] = "master"
    assert memory(*spec).learned_threshold(0.60) is None


def test_the_summary_counts_and_names_the_threshold_in_use():
    s = memory(*labelled(MIXED)).summary(0.60)
    assert (s["total"], s["correct"], s["incorrect"]) == (40, 29, 11)
    assert s["base_threshold"] == 0.60 and s["threshold_in_use"] == 0.70
    quiet = memory(verdict(CORRECT)).summary(0.60)
    assert quiet["learned_threshold"] is None and quiet["threshold_in_use"] == 0.60


# --------------------------------------------------------------------------- #
# Matching with verdicts
# --------------------------------------------------------------------------- #
class KeyedMaster:
    """A master database that records what it was asked, including exclusions."""

    def __init__(self, answers=None):
        self.answers, self.calls = answers or {}, []

    def search_requirement(self, text, threshold=None, embedding=None, exclude_keys=None):
        self.calls.append((text, exclude_keys))
        hit = self.answers.get(text)
        if hit and exclude_keys and requirement_key(hit["requirement"]) in exclude_keys:
            return None
        return hit


def reqs(*texts):
    return [{"id": 10 + i, "text": t, "category": "c", "priority": "p"} for i, t in enumerate(texts)]


def run(requirements, master=None, store=None, feedback=None, **kw):
    kw.setdefault("master_threshold", 0.58)
    kw.setdefault("search_threshold", 0.30)
    return match_requirements(requirements, "New.docx", master_db=master, vectorstore=store,
                              feedback=feedback, **kw)


def test_a_confirmed_historical_match_is_used_without_searching():
    mem = memory(verdict(CORRECT, matched="Old A", source="Old.docx", comments="the old answer"))
    store, master = FakeStore(), KeyedMaster()
    report = run(reqs("Req A"), master, store, mem, historical_threshold=0.60)
    row = report.rows[0]
    assert (row.layer, row.accepted, row.matched_requirement) == (LAYER_HISTORICAL, True, "Old A")
    assert (row.match_source, row.comments, row.match_type, row.feedback) == ("Old.docx", "the old answer", "confirmed", "confirmed")
    assert row.similarity == 1.0
    assert store.calls == [] and master.calls == []                       # nothing was looked up
    assert report.historical == [row] and report.learning["confirmed"] == 1


def test_a_confirmed_master_match_lands_in_the_deviation_list_with_its_response():
    mem = memory(verdict(CORRECT, layer="master", matched="Master wording", source="Master DB (DEV-7)",
                         comments="Agreed response", deviation_id="DEV-7"))
    report = run(reqs("Req A"), KeyedMaster(), FakeStore(), mem)
    row = report.rows[0]
    assert (row.layer, row.deviation_id, row.comments) == (LAYER_MASTER, "DEV-7", "Agreed response")
    assert report.deviation == [row]


def test_a_confirmation_is_used_even_when_the_score_would_not_have_qualified():
    mem = memory(verdict(CORRECT, similarity=0.40))
    report = run(reqs("Req A"), None, FakeStore({"Req A": [hist_hit(0.35, "Old A")]}), mem)
    assert report.rows[0].accepted and report.counts()["no_match"] == 0


def test_a_near_identical_requirement_is_answered_from_a_confirmation_and_marked_learned():
    mem = memory(verdict(CORRECT))
    report = run(reqs("Req A, reworded"), None, FakeStore(), mem, embeddings={10: ALIKE})
    row = report.rows[0]
    assert (row.feedback, row.match_type, row.matched_requirement) == ("learned", "learned", "Old A")
    assert 0.9 <= row.similarity < 1.0 and report.learning["inherited"] == 1


def test_a_rejected_candidate_is_skipped_and_the_next_best_is_used():
    mem = memory(verdict(INCORRECT, matched="Old A"))
    store = FakeStore({"Req A": [hist_hit(0.95, "Old A", "X.docx"), hist_hit(0.80, "Old B", "Y.docx")]})
    report = run(reqs("Req A"), None, store, mem, historical_threshold=0.60)
    row = report.rows[0]
    assert (row.matched_requirement, row.match_source) == ("Old B", "Y.docx")
    assert report.learning["candidates_excluded"] == 1
    assert store.calls[0]["top_k"] == 4                          # asked for one extra to make up for it


def test_when_every_candidate_was_rejected_the_requirement_goes_to_no_match():
    mem = memory(verdict(INCORRECT, matched="Old A"))
    report = run(reqs("Req A"), None, FakeStore({"Req A": [hist_hit(0.95, "Old A")]}), mem)
    assert report.rows[0].layer == LAYER_NONE and report.counts()["no_match"] == 1


def test_a_rejected_master_row_is_not_offered_again():
    mem = memory(verdict(INCORRECT, layer="master", matched="Master wording"))
    master = KeyedMaster({"Req A": master_hit(requirement="Master wording")})
    report = run(reqs("Req A"), master, FakeStore(), mem)
    assert report.counts()["deviation"] == 0
    assert master.calls == [("Req A", {requirement_key("Master wording")})]


def test_a_requirement_with_no_verdicts_is_asked_about_exactly_as_before():
    master = KeyedMaster({"Req B": master_hit()})
    run(reqs("Req B"), master, FakeStore(), memory(verdict(INCORRECT)))
    assert master.calls == [("Req B", None)]


def test_the_learned_threshold_decides_what_is_accepted():
    mem = memory(*labelled(MIXED))                               # learns 0.70
    store = FakeStore({"A": [hist_hit(0.65, "weak")], "B": [hist_hit(0.75, "strong")]})
    report = run(reqs("A", "B"), None, store, mem)
    assert [r.accepted for r in report.rows] == [False, True]
    detail = report.learning["historical_threshold"]
    assert detail["value"] == 0.70 and detail["base"] == config.HISTORICAL_MATCH_THRESHOLD and detail["learned"]


def test_an_explicit_threshold_is_not_overridden_by_learning():
    mem = memory(*labelled(MIXED))
    store = FakeStore({"A": [hist_hit(0.65, "weak")]})
    report = run(reqs("A"), None, store, mem, historical_threshold=0.60)
    assert report.rows[0].accepted and not report.learning["historical_threshold"]["learned"]


def test_learning_can_be_switched_off_for_the_threshold():
    original = config.FEEDBACK_LEARN_THRESHOLD
    config.FEEDBACK_LEARN_THRESHOLD = False
    try:
        store = FakeStore({"A": [hist_hit(0.65, "weak")]})
        report = run(reqs("A"), None, store, memory(*labelled(MIXED)))
    finally:
        config.FEEDBACK_LEARN_THRESHOLD = original
    assert report.rows[0].accepted                               # 0.65 passes the configured 0.60


def test_the_report_mentions_learning_only_when_verdicts_were_consulted():
    plain = run(reqs("A"), None, FakeStore(), None).to_dict()
    informed = run(reqs("A"), None, FakeStore(), memory(verdict(CORRECT, requirement="Z", matched="Q"))).to_dict()
    assert "learning" not in plain and informed["learning"]["verdicts"] == 1


def test_batched_search_asks_for_the_extra_candidates_too():
    class Batch(FakeStore):
        def search_by_vectors(self, vectors, top_k, threshold, exclude_document):
            self.asked = top_k
            return [[hist_hit(0.95, "Old A"), hist_hit(0.80, "Old B")] for _ in vectors]

    store = Batch()
    mem = memory(verdict(INCORRECT, matched="Old A"))
    report = run(reqs("Req A"), None, store, mem, embeddings={10: BASE}, historical_threshold=0.60)
    assert store.asked == 4 and report.rows[0].matched_requirement == "Old B"


def test_a_decimal_point_is_part_of_the_requirement_key():
    # "1.5 bar" and "15 bar" are different requirements: a verdict on one must not touch the other.
    for a, b in [("Design pressure shall be 1.5 bar", "Design pressure shall be 15 bar"),
                 ("Flow 2,5 L/min", "Flow 25 L/min"),
                 ("Tolerance 0.5 mm", "Tolerance 05 mm")]:
        assert requirement_key(a) != requirement_key(b), (a, b)
    # Everything else about the key is unchanged: case, spacing and other punctuation still fold.
    assert requirement_key("Pressure: 1.5 BAR.") == requirement_key("pressure 1.5 bar")
    assert requirement_key("A sentence. Another one") == requirement_key("a sentence another one")


def test_a_verdict_on_one_number_does_not_reach_a_different_number():
    judged = "Design pressure shall be 1.5 bar"
    memory = FeedbackMemory([verdict("incorrect", judged, "Some match")])
    assert memory.rejected_for(requirement_key(judged)) == {requirement_key("Some match")}
    assert memory.rejected_for(requirement_key("Design pressure shall be 15 bar")) == set()


def test_counting_verdicts_does_not_need_their_vectors():
    store = InMemoryFeedbackStore()
    store.record([prepare_item({"requirement_id": 1, "verdict": "correct", "layer": "historical",
                                "matched_requirement": "M", "similarity": 0.9},
                               "A requirement", [0.1, 0.2], 1, "Doc", None)])
    with_vectors = store.load_memory()
    without = store.load_memory(include_vectors=False)
    assert with_vectors.verdicts[0]["requirement_vector"] == [0.1, 0.2]
    assert without.verdicts[0]["requirement_vector"] is None
    assert without.summary(0.6)["correct"] == 1


def test_a_requirement_id_is_not_a_fact_about_the_requirement():
    # The same requirement in two URSs carries a different ID. Its digits must not count as numbers.
    a = "UR_TR-160 - Mass flow meter - Mass flow meter required for spray rate measurement"
    b = "UR_TR-118 - Mass flow meter - Mass flow meter required for spray rate measurement"
    assert same_facts(a, b)
    assert same_facts("URS_BR-01 - General - Supplier shall deliver", "UR_SAF-12: General - Supplier shall deliver")
    # ...but a real difference in the requirement still shows.
    assert not same_facts(a, b.replace("spray rate", "spray rate not"))
    assert not same_facts("UR_TR-1 - Pressure 1.5 bar", "UR_TR-1 - Pressure 15 bar")


def test_a_real_number_that_looks_like_an_id_is_never_thrown_away():
    # Not IDs: no underscore group, so they are left alone and their numbers still count.
    for a, b in [("Class 100 - cleanroom required", "Class 10000 - cleanroom required"),
                 ("ISO-9001 - quality system", "ISO-9002 - quality system"),
                 ("GAMP 5 - category 4 software", "GAMP 4 - category 4 software"),
                 ("REQ-12 - pressure test", "REQ-13 - pressure test")]:
        assert strip_requirement_id(a) == a, a
        assert not same_facts(a, b), (a, b)


def test_strip_requirement_id_only_takes_the_leading_id():
    assert strip_requirement_id("UR_FR-79 - Steam inlet - PID controlled") == "Steam inlet - PID controlled"
    assert strip_requirement_id("URS_BR-01 - General - x") == "General - x"
    # Seen in stored requirements: the ID followed by a space and no dash.
    assert strip_requirement_id("UR_SM-11 Centralise control system") == "Centralise control system"
    assert same_facts("UR_SM-11 Centralise control system", "UR_SM-10 - General - Centralise control system")
    assert strip_requirement_id("The vessel (UR_FR-79 - see above) shall") == "The vessel (UR_FR-79 - see above) shall"
    assert strip_requirement_id("UR_FR-79 - ") == "UR_FR-79 -"      # nothing left: keep the text
    assert strip_requirement_id("") == ""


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

"""
Tests for reviewer responses: the store's version rules, the API endpoints, the live
WebSocket and the hub that feeds it. No database: the in-memory store stands in, and its
version rules are the same ones the SQL enforces (checked against PostgreSQL separately).

    python tests/test_responses.py
"""

import asyncio
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from starlette.websockets import WebSocketDisconnect

from api.events import MAX_QUEUED_EVENTS, LiveHub, saved_event
from test_api import client_for
from utils.responses import MAX_AUTHOR_CHARS, MAX_TEXT_CHARS, InMemoryResponseStore


def put(client, requirement_id, text="An answer", version=0, author="Asha", document_id=7):
    body = {"text": text, "based_on_version": version}
    if author is not None:
        body["author"] = author
    return client.put(f"/api/documents/{document_id}/responses/{requirement_id}", json=body)


def receive_within(websocket, seconds=5):
    """receive_json with a deadline, so a missing event fails the test instead of hanging it."""
    outcome = []
    worker = threading.Thread(target=lambda: outcome.append(websocket.receive_json()), daemon=True)
    worker.start()
    worker.join(seconds)
    assert outcome, f"no event arrived within {seconds}s"
    return outcome[0]


# --------------------------------------------------------------------------- #
# The store's version rules
# --------------------------------------------------------------------------- #
def test_the_first_save_becomes_version_1():
    store = InMemoryResponseStore()
    saved, response = store.save(7, 100, "First", "Asha", based_on_version=0)
    assert saved and response['version'] == 1 and response['text'] == "First"
    assert response['document_id'] == 7 and response['author'] == "Asha"
    assert response['updated_at']


def test_a_save_based_on_the_current_version_goes_through_and_bumps_it():
    store = InMemoryResponseStore()
    store.save(7, 100, "First", "Asha", 0)
    saved, response = store.save(7, 100, "Second", "Ben", 1)
    assert saved and response['version'] == 2 and response['text'] == "Second"
    assert store.get(100)['author'] == "Ben"


def test_a_stale_save_changes_nothing_and_returns_what_is_stored():
    store = InMemoryResponseStore()
    store.save(7, 100, "First", "Asha", 0)
    store.save(7, 100, "Second", "Ben", 1)

    saved, current = store.save(7, 100, "Mine, written against version 1", "Cleo", 1)

    assert not saved
    assert (current['text'], current['author'], current['version']) == ("Second", "Ben", 2)
    assert store.get(100)['text'] == "Second"


def test_claiming_nothing_exists_when_something_does_is_a_conflict():
    store = InMemoryResponseStore()
    store.save(7, 100, "First", "Asha", 0)
    saved, current = store.save(7, 100, "Mine", "Ben", based_on_version=0)
    assert not saved and current['text'] == "First"


def test_updating_a_response_that_does_not_exist_is_a_conflict_with_version_0():
    saved, current = InMemoryResponseStore().save(7, 100, "Mine", "Ben", based_on_version=3)
    assert not saved and current['version'] == 0


def test_two_saves_racing_for_the_same_version_cannot_both_win():
    store = InMemoryResponseStore()
    store.save(7, 100, "Start", "Asha", 0)
    wins, barrier = [], threading.Barrier(16)

    def attempt(n):
        barrier.wait()
        saved, _ = store.save(7, 100, f"writer {n}", f"w{n}", based_on_version=1)
        wins.append(saved)

    threads = [threading.Thread(target=attempt, args=(n,)) for n in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert wins.count(True) == 1 and store.get(100)['version'] == 2


def test_a_cleared_response_is_saved_as_empty_not_forgotten():
    store = InMemoryResponseStore()
    store.save(7, 100, "Something", "Asha", 0)
    saved, response = store.save(7, 100, "", "Asha", 1)
    assert saved and response['text'] == "" and store.get(100) is not None


def test_responses_are_listed_per_document_in_requirement_order():
    store = InMemoryResponseStore()
    store.save(7, 102, "c", None, 0)
    store.save(7, 100, "a", None, 0)
    store.save(9, 200, "other doc", None, 0)
    assert [r['requirement_id'] for r in store.list_for_document(7)] == [100, 102]
    assert [r['requirement_id'] for r in store.list_for_document(9)] == [200]
    assert store.list_for_document(5) == []


def test_listeners_hear_about_saves_but_not_refusals():
    store, heard = InMemoryResponseStore(), []
    store.add_listener(heard.append)
    store.save(7, 100, "First", "Asha", 0)
    store.save(7, 100, "Stale", "Ben", 0)             # refused
    assert [r['version'] for r in heard] == [1]


def test_what_is_returned_cannot_be_used_to_alter_the_store():
    store = InMemoryResponseStore()
    store.save(7, 100, "First", "Asha", 0)
    store.get(100)['text'] = "tampered"
    assert store.get(100)['text'] == "First"


# --------------------------------------------------------------------------- #
# The endpoints
# --------------------------------------------------------------------------- #
def test_there_are_no_responses_until_someone_saves_one():
    with client_for() as (client, _):
        assert client.get("/api/documents/7/responses").json() == []


def test_saving_a_response_returns_it_at_version_1():
    with client_for() as (client, _):
        response = put(client, 7, "We comply.", author="Asha")
    body = response.json()
    assert response.status_code == 200
    assert (body['requirement_id'], body['document_id'], body['text'], body['author'], body['version']) == (
        7, 7, "We comply.", "Asha", 1)


def test_saved_responses_are_listed():
    with client_for() as (client, _):
        put(client, 7, "one")
        put(client, 9, "two")
        listed = client.get("/api/documents/7/responses").json()
    assert [(r['requirement_id'], r['text']) for r in listed] == [(7, "one"), (9, "two")]


def test_a_save_based_on_the_current_version_updates_it():
    with client_for() as (client, _):
        put(client, 7, "one", version=0)
        second = put(client, 7, "two", version=1, author="Ben")
    assert second.status_code == 200 and second.json()['version'] == 2 and second.json()['author'] == "Ben"


def test_a_stale_save_is_a_409_that_carries_what_is_stored():
    with client_for() as (client, _):
        put(client, 7, "Asha's answer", version=0, author="Asha")
        stale = put(client, 7, "Ben's answer", version=0, author="Ben")
        stored = client.get("/api/documents/7/responses").json()[0]

    assert stale.status_code == 409
    body = stale.json()
    assert "Asha saved a newer version first" in body['detail']
    assert body['current']['text'] == "Asha's answer" and body['current']['version'] == 1
    assert stored['text'] == "Asha's answer"                 # Ben's did not overwrite it


def test_a_409_for_a_response_that_no_longer_exists_says_so():
    with client_for() as (client, _):
        gone = put(client, 7, "x", version=4)
    assert gone.status_code == 409 and "no longer exists" in gone.json()['detail']


def test_a_requirement_from_another_document_is_refused():
    with client_for() as (client, _):
        # Requirement 20 belongs to Other.docx (document 9), not Doc.docx (document 7).
        refused = put(client, 20, "x", document_id=7)
        assert refused.status_code == 404 and "not part of document 7" in refused.json()['detail']
        assert client.get("/api/documents/7/responses").json() == []


def test_an_unknown_document_or_requirement_is_404():
    with client_for() as (client, _):
        assert put(client, 7, "x", document_id=999).status_code == 404
        assert put(client, 99999, "x").status_code == 404
        assert client.get("/api/documents/999/responses").status_code == 404


def test_invalid_bodies_are_422():
    with client_for() as (client, _):
        assert put(client, 7, "x" * (MAX_TEXT_CHARS + 1)).status_code == 422
        assert put(client, 7, "x", version=-1).status_code == 422
        assert put(client, 7, "x", author="a" * (MAX_AUTHOR_CHARS + 1)).status_code == 422
        assert client.put("/api/documents/7/responses/7", json={"text": "x"}).status_code == 422   # no version
        assert client.get("/api/documents/7/responses").json() == []


def test_the_longest_allowed_response_is_accepted():
    with client_for() as (client, _):
        assert put(client, 7, "x" * MAX_TEXT_CHARS).status_code == 200


def test_the_author_is_tidied_and_a_blank_one_becomes_none():
    with client_for() as (client, _):
        assert put(client, 7, "a", author="  Asha\tPatel \x00 ").json()['author'] == "Asha Patel"
        assert put(client, 8, "b", author="   ").json()['author'] is None
        assert put(client, 9, "c", author=None).json()['author'] is None


def test_an_empty_response_can_be_saved():
    with client_for() as (client, _):
        put(client, 7, "something")
        cleared = put(client, 7, "", version=1)
    assert cleared.status_code == 200 and cleared.json()['text'] == ""


# --------------------------------------------------------------------------- #
# History
# --------------------------------------------------------------------------- #
def test_every_save_is_recorded_newest_first_with_who_wrote_it():
    store = InMemoryResponseStore()
    store.save(7, 100, "first", "Asha", 0)
    store.save(7, 100, "second", "Ben", 1)
    store.save(7, 100, "third", "Cleo", 2)

    history = store.history(100)
    assert [(v['version'], v['text'], v['author']) for v in history] == [
        (3, "third", "Cleo"), (2, "second", "Ben"), (1, "first", "Asha")]
    assert all(v['requirement_id'] == 100 and v['saved_at'] for v in history)


def test_an_overwritten_answer_can_still_be_read_back():
    """The point of history: Ben's overwrite does not destroy Asha's text."""
    store = InMemoryResponseStore()
    store.save(7, 100, "Asha's careful answer", "Asha", 0)
    store.save(7, 100, "Ben's overwrite", "Ben", 1)
    assert store.get(100)['text'] == "Ben's overwrite"
    assert "Asha's careful answer" in [v['text'] for v in store.history(100)]


def test_a_refused_save_leaves_no_trace_in_the_history():
    store = InMemoryResponseStore()
    store.save(7, 100, "first", "Asha", 0)
    store.save(7, 100, "stale", "Ben", 0)                   # refused
    store.save(7, 100, "stale again", "Ben", 5)             # refused
    assert [v['text'] for v in store.history(100)] == ["first"]


def test_history_is_kept_per_requirement():
    store = InMemoryResponseStore()
    store.save(7, 100, "a", "Asha", 0)
    store.save(7, 101, "b", "Asha", 0)
    assert [v['text'] for v in store.history(100)] == ["a"]
    assert [v['text'] for v in store.history(101)] == ["b"]
    assert store.history(999) == []


def test_history_can_be_limited_to_the_most_recent():
    store = InMemoryResponseStore()
    for n in range(5):
        store.save(7, 100, f"v{n + 1}", "Asha", n)
    assert [v['version'] for v in store.history(100, limit=2)] == [5, 4]


def test_a_cleared_response_is_in_the_history_as_empty():
    store = InMemoryResponseStore()
    store.save(7, 100, "something", "Asha", 0)
    store.save(7, 100, "", "Asha", 1)
    assert [v['text'] for v in store.history(100)] == ["", "something"]


def test_restoring_is_an_ordinary_save_that_adds_a_version_and_keeps_the_rest():
    store = InMemoryResponseStore()
    store.save(7, 100, "original", "Asha", 0)
    store.save(7, 100, "overwritten by mistake", "Ben", 1)

    saved, restored = store.save(7, 100, "original", "Asha", 2)         # restore version 1's text

    assert saved and restored['version'] == 3 and restored['text'] == "original"
    assert [v['text'] for v in store.history(100)] == ["original", "overwritten by mistake", "original"]


def test_what_history_returns_cannot_be_used_to_rewrite_it():
    store = InMemoryResponseStore()
    store.save(7, 100, "first", "Asha", 0)
    store.history(100)[0]['text'] = "tampered"
    assert store.history(100)[0]['text'] == "first"


# --------------------------------------------------------------------------- #
# The history endpoint
# --------------------------------------------------------------------------- #
def history_of(client, requirement_id, document_id=7, query=""):
    return client.get(f"/api/documents/{document_id}/responses/{requirement_id}/history{query}")


def test_a_requirement_nobody_has_answered_has_no_history():
    with client_for() as (client, _):
        response = history_of(client, 7)
    assert response.status_code == 200 and response.json() == []


def test_the_history_lists_every_version_newest_first_including_overwritten_ones():
    with client_for() as (client, _):
        put(client, 7, "Asha's answer", version=0, author="Asha")
        put(client, 7, "Ben's overwrite", version=1, author="Ben")
        history = history_of(client, 7).json()

    assert [(v['version'], v['text'], v['author']) for v in history] == [
        (2, "Ben's overwrite", "Ben"), (1, "Asha's answer", "Asha")]
    assert set(history[0]) == {'requirement_id', 'version', 'text', 'author', 'saved_at'}


def test_a_refused_save_does_not_appear_in_the_history():
    with client_for() as (client, _):
        put(client, 7, "first", version=0)
        assert put(client, 7, "stale", version=0).status_code == 409
        assert [v['text'] for v in history_of(client, 7).json()] == ["first"]


def test_restoring_through_the_api_adds_a_version_on_top():
    with client_for() as (client, _):
        put(client, 7, "original", version=0, author="Asha")
        put(client, 7, "mistake", version=1, author="Ben")
        restored = put(client, 7, "original", version=2, author="Asha")
        history = history_of(client, 7).json()

    assert restored.json()['version'] == 3
    assert [v['text'] for v in history] == ["original", "mistake", "original"]


def test_history_defaults_to_50_versions_and_honours_a_limit():
    with client_for() as (client, _):
        for n in range(55):
            assert put(client, 7, f"v{n + 1}", version=n).status_code == 200
        assert len(history_of(client, 7).json()) == 50
        assert [v['version'] for v in history_of(client, 7, query="?limit=3").json()] == [55, 54, 53]


def test_history_limit_is_validated():
    with client_for() as (client, _):
        assert history_of(client, 7, query="?limit=0").status_code == 422
        assert history_of(client, 7, query="?limit=201").status_code == 422
        assert history_of(client, 7, query="?limit=200").status_code == 200


def test_history_of_an_unknown_document_or_a_foreign_requirement_is_404():
    with client_for() as (client, _):
        assert history_of(client, 7, document_id=999).status_code == 404
        foreign = history_of(client, 20, document_id=7)          # requirement 20 is in document 9
        assert foreign.status_code == 404 and "not part of document 7" in foreign.json()['detail']
        assert history_of(client, 99999).status_code == 404


# --------------------------------------------------------------------------- #
# Live updates over the WebSocket
# --------------------------------------------------------------------------- #
def test_a_save_is_pushed_to_everyone_watching_the_document():
    with client_for() as (client, _):
        with client.websocket_connect("/api/documents/7/live") as first, \
                client.websocket_connect("/api/documents/7/live") as second:
            put(client, 7, "Pushed", author="Asha")
            for socket in (first, second):
                event = receive_within(socket)
                assert event['type'] == 'response_saved' and event['document_id'] == 7
                assert event['response']['text'] == "Pushed" and event['response']['version'] == 1
                assert event['response']['author'] == "Asha"


def test_only_the_watchers_of_that_document_hear_about_it():
    with client_for() as (client, _):
        with client.websocket_connect("/api/documents/9/live") as other_document, \
                client.websocket_connect("/api/documents/7/live") as this_document:
            put(client, 7, "For document 7")
            assert receive_within(this_document)['response']['text'] == "For document 7"
            put(client, 20, "For document 9", document_id=9)
            # The document-9 watcher's first event is its own, not document 7's.
            assert receive_within(other_document)['response']['text'] == "For document 9"


def test_a_refused_save_pushes_nothing():
    with client_for() as (client, _):
        put(client, 7, "first")
        with client.websocket_connect("/api/documents/7/live") as watcher:
            put(client, 7, "stale", version=0)                 # 409
            put(client, 7, "real update", version=1)           # 200
            assert receive_within(watcher)['response']['text'] == "real update"


def test_an_unknown_document_cannot_be_watched():
    with client_for() as (client, _):
        try:
            with client.websocket_connect("/api/documents/999/live"):
                raise AssertionError("expected the connection to be refused")
        except WebSocketDisconnect as exc:
            assert exc.code == 4404


def test_closing_a_socket_stops_the_server_tracking_it():
    with client_for() as (client, _):
        hub = client.app.state.hub
        with client.websocket_connect("/api/documents/7/live"):
            for _ in range(100):
                if hub.subscriber_count(7):
                    break
                threading.Event().wait(0.02)
            assert hub.subscriber_count(7) == 1
        for _ in range(100):
            if hub.subscriber_count(7) == 0:
                break
            threading.Event().wait(0.02)
        assert hub.subscriber_count() == 0


# --------------------------------------------------------------------------- #
# The hub
# --------------------------------------------------------------------------- #
def run(coroutine):
    return asyncio.run(coroutine)


def test_the_hub_delivers_to_subscribers_of_that_document_only():
    async def scenario():
        hub = LiveHub()
        mine, other = hub.subscribe(1), hub.subscribe(2)
        hub.publish({'type': 'x', 'document_id': 1, 'n': 1})
        assert (await asyncio.wait_for(mine.queue.get(), 2))['n'] == 1
        await asyncio.sleep(0.05)
        assert other.queue.empty()

    run(scenario())


def test_the_hub_can_be_published_to_from_another_thread():
    async def scenario():
        hub = LiveHub()
        subscription = hub.subscribe(1)
        threading.Thread(target=lambda: hub.publish({'type': 'x', 'document_id': 1, 'n': 7})).start()
        assert (await asyncio.wait_for(subscription.queue.get(), 2))['n'] == 7

    run(scenario())


def test_unsubscribing_stops_delivery_and_forgets_the_document():
    async def scenario():
        hub = LiveHub()
        subscription = hub.subscribe(1)
        assert hub.subscriber_count(1) == 1
        hub.unsubscribe(subscription)
        hub.unsubscribe(subscription)                     # twice is harmless
        assert hub.subscriber_count() == 0
        hub.publish({'type': 'x', 'document_id': 1})
        await asyncio.sleep(0.05)
        assert subscription.queue.empty()

    run(scenario())


def test_publish_to_all_reaches_every_document():
    async def scenario():
        hub = LiveHub()
        a, b = hub.subscribe(1), hub.subscribe(2)
        hub.publish_to_all({'type': 'resync'})
        assert (await asyncio.wait_for(a.queue.get(), 2))['type'] == 'resync'
        assert (await asyncio.wait_for(b.queue.get(), 2))['type'] == 'resync'

    run(scenario())


def test_a_subscriber_that_stops_reading_is_flagged_not_allowed_to_grow_without_bound():
    async def scenario():
        hub = LiveHub()
        slow = hub.subscribe(1)
        for n in range(MAX_QUEUED_EVENTS + 25):
            hub.publish({'type': 'x', 'document_id': 1, 'n': n})
        await asyncio.sleep(0.2)
        assert slow.queue.qsize() == MAX_QUEUED_EVENTS and slow.overflowed

    run(scenario())


def test_saved_event_shape():
    response = {'document_id': 7, 'requirement_id': 3, 'text': 't', 'version': 2}
    assert saved_event(response) == {'type': 'response_saved', 'document_id': 7, 'response': response}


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

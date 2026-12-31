"""
Tests for the HTTP API (api/).

The app runs against fakes: an in-memory job queue and a fake repository, so no
database, worker process or model is involved. Jobs are executed by running a
real procrastinate worker against the in-memory queue.

    python tests/test_api.py
"""

import asyncio
import json
import os
import socket
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient
from procrastinate.testing import InMemoryConnector
from starlette.websockets import WebSocketDisconnect

import config
from api.auth import COOKIE
from api.main import create_app
from test_ingest import make_docx
from test_jobs import FakeRepository, make_services, run_match_worker, run_worker
from utils import jobs
from utils.job_store import InMemoryJobStore

config.ALLOWED_HOSTS = ("testserver",)          # the name the test client sends


def sign_in(client, name="Asha"):
    """Make the client this person from here on, with an account but without the slow password."""
    accounts = client.app.state.services.accounts
    email = f"{name.lower()}@{accounts.domain}"
    known = accounts.store.find(email)
    user = known.user if known else accounts.store.add(email, name, "no password")
    client.cookies.clear()
    client.cookies.set(COOKIE, accounts.open_session(user))


@contextmanager
def client_for(services=None, signed_in=True):
    """A test client wired to an in-memory queue and fake services, signed in as Asha."""
    services = services or make_services()
    previous = jobs.set_services(services)           # what the worker will use
    try:
        with jobs.app.replace_connector(InMemoryConnector()):
            with TestClient(create_app(services, serve_frontend=False)) as client:
                if signed_in:
                    sign_in(client)
                yield client, services
    finally:
        jobs.set_services(previous)


# --------------------------------------------------------------------------- #
# Health and documents
# --------------------------------------------------------------------------- #
def test_health_reports_ok_when_both_databases_answer():
    with client_for() as (client, _):
        body = client.get("/api/health").json()
    assert body == {'status': 'ok', 'requirements_db': True, 'jobs_db': True}


def test_health_degrades_when_the_requirements_db_is_down():
    services = make_services()
    services.repository.check_connection = lambda: False
    with client_for(services) as (client, _):
        body = client.get("/api/health").json()
    assert body['status'] == 'degraded' and body['requirements_db'] is False


def test_list_documents():
    with client_for() as (client, _):
        docs = client.get("/api/documents").json()
    assert {d['id'] for d in docs} == {7, 9}
    assert {'id', 'name', 'requirement_count', 'customer', 'machine_types'} == set(docs[0])
    assert docs[0]['customer'] is None and docs[0]['machine_types'] == []


# --------------------------------------------------------------------------- #
# Customer and machine type
# --------------------------------------------------------------------------- #
@contextmanager
def machine_types(*values):
    """config.MACHINE_TYPES for the length of a test."""
    before = list(config.MACHINE_TYPES)
    config.MACHINE_TYPES[:] = values
    try:
        yield
    finally:
        config.MACHINE_TYPES[:] = before


def upload(client, **data):
    return client.post("/api/documents", data=data,
                       files={'file': ('New.docx', docx_bytes(), 'application/octet-stream')})


def test_upload_files_the_customer_and_machine_types_before_the_job_runs():
    with machine_types('Coater', 'Granulator'), client_for() as (client, services):
        response = upload(client, customer='  Zydus ', machine_types=['granulator', 'Coater'])
        assert response.status_code == 202
        options = client.get("/api/profile-options").json()

    assert services.profiles.all()['New.docx'] == {
        'customer': 'Zydus', 'machine_types': ['Coater', 'Granulator']}
    assert options == {'customers': ['Zydus'], 'machine_types': ['Coater', 'Granulator']}


def test_a_customer_typed_differently_joins_the_one_on_file():
    services = make_services()
    services.profiles.save('Old.docx', 'Zydus Lifesciences')
    with client_for(services) as (client, _):
        upload(client, customer='zydus  lifesciences')
        options = client.get("/api/profile-options").json()
    assert options['customers'] == ['Zydus Lifesciences']


def test_an_unknown_machine_type_is_refused_and_nothing_is_kept():
    with machine_types('Coater'), client_for() as (client, services):
        response = upload(client, customer='Zydus', machine_types=['Spaceship'])
    assert response.status_code == 422 and 'Spaceship' in response.json()['detail']
    assert services.profiles.all() == {}


def test_reading_comments_only_files_nothing():
    with client_for() as (client, services):
        assert upload(client, mode='comments', customer='Zydus').status_code == 202
    assert services.profiles.all() == {}


def test_a_file_name_stored_for_another_customer_is_refused():
    services = make_services()
    name = services.repository.list_documents()[0]['name']
    services.profiles.save(name, 'Zydus')

    def send(client, **data):
        return client.post("/api/documents", data=data, files={
            'file': (name, docx_bytes(), 'application/octet-stream')})

    with client_for(services) as (client, _):
        for data in ({}, {'force': 'true'}, {'mode': 'store'}):
            refused = send(client, customer='Cipla', **data)
            assert refused.status_code == 409 and 'Zydus' in refused.json()['detail'], data
        assert services.profiles.all()[name]['customer'] == 'Zydus'
        assert send(client, customer='ZYDUS').status_code == 202        # the same customer


def test_the_customer_a_file_names_is_suggested_as_it_is_on_file():
    from test_deviation_list import deviation_docx
    services = make_services()
    services.profiles.save('Old.docx', 'ALPHA PHARMA LIMITED')
    with client_for(services) as (client, _):
        def suggest(content):
            answer = client.post("/api/documents/customer", files={
                'file': ('List.docx', content, 'application/octet-stream')})
            assert answer.status_code == 200
            return answer.json()
        assert suggest(deviation_docx(customer='Alpha Pharma - Unit 2, Pune')) == {
            'customer': 'ALPHA PHARMA LIMITED'}
        assert suggest(docx_bytes()) == {'customer': None}
        assert suggest(b'not a Word file') == {'customer': None}
    assert set(services.profiles.all()) == {'Old.docx'}


def test_a_stored_document_can_be_given_its_customer_later():
    with machine_types('Coater'), client_for() as (client, services):
        saved = client.put("/api/documents/7/profile",
                           json={'customer': 'IGL', 'machine_types': ['coater']})
        assert saved.json() == {'customer': 'IGL', 'machine_types': ['Coater']}
        docs = {d['id']: d for d in client.get("/api/documents").json()}
        # No machine types sent means none; an empty customer keeps the one on file.
        again = client.put("/api/documents/7/profile", json={'customer': ''}).json()
        assert client.put("/api/documents/999/profile", json={}).status_code == 404

    assert docs[7]['customer'] == 'IGL' and docs[7]['machine_types'] == ['Coater']
    assert docs[9]['customer'] is None
    assert again == {'customer': 'IGL', 'machine_types': []}


def test_document_requirements_with_comments_parsed():
    services = make_services()
    services.repository.ROWS = {'Doc.docx': [
        {'id': 7, 'requirement': 'A', 'comments': json.dumps({'count': 1, 'comments': [
            {'comment_text': 'We comply', 'author': 'Asha', 'comment_type': 'response'}]}),
         'category': 'safety', 'priority': 'high', 'extraction_type': 'x'},
        {'id': 8, 'requirement': 'B', 'comments': None, 'category': 'c', 'priority': 'p',
         'extraction_type': 'x'}]}
    with client_for(services) as (client, _):
        rows = client.get("/api/documents/7/requirements").json()
        commented = client.get("/api/documents/7/requirements?only_commented=true").json()

    assert rows[0] == {'id': 7, 'text': 'A', 'category': 'safety', 'priority': 'high', 'picture': None,
                       'comments': [{'text': 'We comply', 'author': 'Asha', 'type': 'response',
                                     'picture': None}]}
    assert rows[1]['comments'] == []
    assert [r['id'] for r in commented] == [7]


def test_requirements_paging():
    with client_for() as (client, _):
        page = client.get("/api/documents/7/requirements?limit=1&offset=1").json()
    assert [r['text'] for r in page] == ['B']


def test_unknown_document_is_404():
    with client_for() as (client, _):
        assert client.get("/api/documents/999/requirements").status_code == 404
        assert client.post("/api/documents/999/match").status_code == 404


def test_requirements_paging_limits_are_validated():
    with client_for() as (client, _):
        assert client.get("/api/documents/7/requirements?limit=0").status_code == 422
        assert client.get("/api/documents/7/requirements?offset=-1").status_code == 422


# --------------------------------------------------------------------------- #
# Match jobs
# --------------------------------------------------------------------------- #
def test_match_request_returns_202_and_a_queued_job():
    with client_for() as (client, _):
        response = client.post("/api/documents/7/match")
        assert response.status_code == 202
        job_id = response.json()['job_id']

        job = client.get(f"/api/jobs/{job_id}").json()
    assert job['status'] == 'queued'
    assert job['document_id'] == 7 and job['queue'] == 'match'


# --------------------------------------------------------------------------- #
# The job list: the way back to an earlier result
# --------------------------------------------------------------------------- #
def test_the_job_list_is_empty_before_anything_has_run():
    with client_for() as (client, _):
        response = client.get("/api/jobs")
    assert response.status_code == 200 and response.json() == []


def test_the_job_list_shows_uploads_and_matches_newest_first():
    with client_for() as (client, _):
        upload_id = post_upload(client, "New Spec.docx", docx_bytes()).json()['job_id']
        match_id = client.post("/api/documents/7/match").json()['job_id']
        listed = client.get("/api/jobs").json()

    assert [job['id'] for job in listed] == [match_id, upload_id]
    assert (listed[0]['task'], listed[0]['document_id']) == ('match_document', 7)
    assert (listed[1]['task'], listed[1]['document_name']) == ('process_document', 'New Spec.docx')
    assert {job['status'] for job in listed} == {'queued'}


def test_the_job_list_leaves_out_upkeep_jobs():
    with client_for() as (client, _):
        match_id = client.post("/api/documents/7/match").json()['job_id']
        asyncio.run(jobs.recover_stalled_jobs.defer_async(timestamp=1))
        listed = client.get("/api/jobs").json()
    assert [job['id'] for job in listed] == [match_id]


def test_the_job_list_reports_finished_jobs_and_honours_the_limit():
    with client_for() as (client, _):
        first = client.post("/api/documents/7/match").json()['job_id']
        second = client.post("/api/documents/7/match").json()['job_id']
        run_match_worker()

        listed = client.get("/api/jobs").json()
        limited = client.get("/api/jobs", params={'limit': 1}).json()
        too_many = client.get("/api/jobs", params={'limit': 500})

    assert [job['id'] for job in listed] == [second, first]
    assert {job['status'] for job in listed} == {'succeeded'}
    assert [job['id'] for job in limited] == [second]
    assert too_many.status_code == 422


def test_the_job_list_carries_when_each_job_was_queued():
    class DatedStore(InMemoryJobStore):
        def get_queued_times(self, job_ids):
            return {job_id: '2026-12-11T10:44:41+05:30' for job_id in job_ids}

    services = make_services(store=DatedStore())
    with client_for(services) as (client, _):
        job_id = client.post("/api/documents/7/match").json()['job_id']
        listed = client.get("/api/jobs").json()
    assert listed[0]['id'] == job_id
    assert listed[0]['created_at'] == '2026-12-11T10:44:41+05:30'


def test_result_is_409_while_the_job_has_not_run():
    with client_for() as (client, _):
        job_id = client.post("/api/documents/7/match").json()['job_id']
        response = client.get(f"/api/jobs/{job_id}/result")
    assert response.status_code == 409


def test_a_finished_job_returns_the_three_tables():
    with client_for() as (client, _):
        job_id = client.post("/api/documents/7/match").json()['job_id']
        run_match_worker()

        job = client.get(f"/api/jobs/{job_id}").json()
        result = client.get(f"/api/jobs/{job_id}/result").json()

    assert job['status'] == 'succeeded'
    assert (job['stage'], job['done'], job['total']) == ('historical', 2, 2)
    assert result['document'] == {'id': 7, 'name': 'Doc.docx'}
    assert result['counts'] == {'total': 3, 'deviation': 1, 'historical': 1, 'no_match': 1}
    assert result['deviation'][0]['requirement'] == 'A'


def test_a_failed_job_reports_its_error_and_has_no_result():
    services = make_services()
    with client_for(services) as (client, _):
        # Enqueue directly: the API refuses a missing document before it gets that far.
        job_id = jobs.match_document.defer(document_id=999)
        run_match_worker()

        job = client.get(f"/api/jobs/{job_id}").json()
        result = client.get(f"/api/jobs/{job_id}/result")

    assert job['status'] == 'failed'
    assert 'No document with id 999' in job['error']
    assert result.status_code == 404


def test_a_number_too_big_to_be_a_job_is_a_404_not_a_server_error():
    with client_for() as (client, _):
        for path in ("/api/jobs/99999999999999999999", "/api/jobs/99999999999999999999/result",
                     "/api/jobs/99999999999999999999/events", "/api/jobs/0", "/api/jobs/-5"):
            assert client.get(path).status_code == 404, path


def test_a_count_too_big_for_the_database_is_refused_up_front():
    with client_for() as (client, _):
        huge = "99999999999999999999"
        assert client.get(f"/api/documents/7/requirements?offset={huge}").status_code == 422
        body = {'text': 'x', 'based_on_version': int(huge)}
        assert client.put("/api/documents/7/responses/1", json=body).status_code == 422


def test_unknown_job_is_404_everywhere():
    with client_for() as (client, _):
        assert client.get("/api/jobs/12345").status_code == 404
        assert client.get("/api/jobs/12345/result").status_code == 404
        assert client.get("/api/jobs/12345/events").status_code == 404


# --------------------------------------------------------------------------- #
# Server-sent events
# --------------------------------------------------------------------------- #
def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields['event'], json.loads(fields['data'])))
    return events


def test_event_stream_ends_with_done_for_a_finished_job():
    with client_for() as (client, _):
        job_id = client.post("/api/documents/7/match").json()['job_id']
        run_match_worker()
        with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
            assert response.headers['content-type'].startswith("text/event-stream")
            assert 'content-encoding' not in response.headers    # compressing would hold it back
            events = parse_sse("".join(response.iter_text()))

    names = [name for name, _ in events]
    assert names == ['progress', 'done']
    assert events[-1][1]['status'] == 'succeeded'
    assert events[-1][1]['done'] == events[-1][1]['total'] == 2


def test_event_stream_ends_with_failed_for_a_failed_job():
    with client_for() as (client, _):
        job_id = jobs.match_document.defer(document_id=999)
        run_match_worker()
        with client.stream("GET", f"/api/jobs/{job_id}/events") as response:
            events = parse_sse("".join(response.iter_text()))

    assert events[-1][0] == 'failed'
    assert 'No document with id 999' in events[-1][1]['error']


# --------------------------------------------------------------------------- #
# Master database statistics
# --------------------------------------------------------------------------- #
STATS = {"available": True, "total_requirements": 233, "requirements_with_responses": 230,
         "requirements_without_responses": 3, "unique_deviation_ids": 233}


def test_master_database_statistics_come_from_the_workbook_reader():
    services = make_services()
    services._master_statistics = lambda: dict(STATS)
    with client_for(services) as (client, _):
        response = client.get("/api/master-database")
    assert response.status_code == 200 and response.json() == STATS


def test_an_unreadable_workbook_is_reported_as_unavailable_with_a_200():
    services = make_services()
    services._master_statistics = lambda: {**STATS, "available": False, "total_requirements": 0,
                                           "requirements_with_responses": 0,
                                           "requirements_without_responses": 0, "unique_deviation_ids": 0}
    with client_for(services) as (client, _):
        body = client.get("/api/master-database").json()
    assert body["available"] is False and body["total_requirements"] == 0


# --------------------------------------------------------------------------- #
# Uploads
# --------------------------------------------------------------------------- #
PDF = b'%PDF-1.7\n' + b'x' * 200
DOC = b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1' + b'x' * 200


def docx_bytes(comment=True):
    with tempfile.TemporaryDirectory() as tmp:
        return make_docx(Path(tmp) / "x.docx", comment=comment).read_bytes()


def post_upload(client, name, data, **form):
    return client.post("/api/documents", files={"file": (name, data, "application/octet-stream")},
                       data={k: str(v).lower() if isinstance(v, bool) else v for k, v in form.items()})


def stored_files(services):
    return [p for p in Path(services.uploads_dir).rglob("*") if p.is_file()]


def test_a_docx_upload_returns_202_a_job_and_keeps_the_file_for_the_worker():
    with client_for() as (client, services):
        response = post_upload(client, "New Spec.docx", docx_bytes())
        assert response.status_code == 202
        body = response.json()
        job = client.get(f"/api/jobs/{body['job_id']}").json()

    assert body['existing'] is False and body['document_id'] is None   # no id until it is stored
    assert (job['queue'], job['task'], job['mode']) == ('extract', 'process_document', 'match')
    assert job['document_name'] == 'New Spec.docx' and job['status'] == 'queued'
    assert len(stored_files(services)) == 1


def test_each_file_type_is_queued_for_its_own_worker():
    with client_for() as (client, _):
        queues = {}
        for name, data in (("a.docx", docx_bytes()), ("b.doc", DOC), ("c.pdf", PDF)):
            job_id = post_upload(client, name, data).json()['job_id']
            queues[name] = client.get(f"/api/jobs/{job_id}").json()['queue']
    assert queues == {"a.docx": "extract", "b.doc": "convert", "c.pdf": "ocr"}


def test_the_mode_is_passed_through_and_defaults_to_match():
    with client_for() as (client, _):
        default = client.get(f"/api/jobs/{post_upload(client, 'a.docx', docx_bytes()).json()['job_id']}").json()
        store = client.get(f"/api/jobs/{post_upload(client, 'b.docx', docx_bytes(), mode='store').json()['job_id']}").json()
    assert default['mode'] == 'match' and store['mode'] == 'store'


def test_a_stored_document_goes_straight_to_matching_without_reading_the_file():
    with client_for() as (client, services):
        response = post_upload(client, "Doc.docx", docx_bytes())          # Doc.docx is id 7
        body = response.json()
        job = client.get(f"/api/jobs/{body['job_id']}").json()

    assert response.status_code == 202
    assert body['existing'] is True and body['document_id'] == 7
    assert (job['task'], job['queue'], job['document_id']) == ('match_document', 'match', 7)
    assert stored_files(services) == []                     # nothing was saved


def test_storing_a_stored_document_does_nothing():
    with client_for() as (client, services):
        response = post_upload(client, "Doc.docx", docx_bytes(), mode='store')
    assert response.status_code == 200
    assert response.json() == {'document_id': 7, 'job_id': None, 'existing': True,
                               'message': "'Doc.docx' is already stored; nothing to do. Set force to read it again."}
    assert stored_files(services) == []


def test_force_reads_a_stored_document_again():
    with client_for() as (client, services):
        response = post_upload(client, "Doc.docx", docx_bytes(), mode='store', force=True)
        job = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert response.status_code == 202 and response.json()['existing'] is True
    assert job['task'] == 'process_document'
    assert len(stored_files(services)) == 1


def test_comments_mode_always_reads_the_file():
    with client_for() as (client, services):
        response = post_upload(client, "Doc.docx", docx_bytes(), mode='comments')
        job = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert response.status_code == 202 and job['task'] == 'process_document'
    assert len(stored_files(services)) == 1


def test_unsupported_and_mismatched_files_are_refused_and_leave_nothing_behind():
    cases = [
        ("sheet.xlsx", b'PK\x03\x04' + b'x' * 50, 415, "Excel"),
        ("notes.txt", b'hello world', 415, "Unsupported"),
        ("fake.docx", b'this is not a zip file', 415, "does not look like"),
        ("really.docx", PDF, 415, "does not look like"),
        ("empty.pdf", b'', 400, "empty"),
    ]
    with client_for() as (client, services):
        for name, data, status, fragment in cases:
            response = post_upload(client, name, data)
            assert response.status_code == status, (name, response.status_code, response.text)
            assert fragment in response.json()['detail'], (name, response.json())
        assert stored_files(services) == [] and list(Path(services.uploads_dir).iterdir()) == []


def test_an_unknown_mode_is_422_and_a_missing_file_is_422():
    with client_for() as (client, _):
        assert post_upload(client, "a.docx", docx_bytes(), mode='bogus').status_code == 422
        assert client.post("/api/documents", data={'mode': 'match'}).status_code == 422


def test_an_oversized_upload_is_413():
    import config
    original = config.MAX_UPLOAD_MB
    config.MAX_UPLOAD_MB = 0                      # any non-empty file is now too big
    try:
        with client_for() as (client, services):
            response = post_upload(client, "a.docx", docx_bytes())
            assert response.status_code == 413 and 'limit' in response.json()['detail']
            assert stored_files(services) == []
    finally:
        config.MAX_UPLOAD_MB = original


def test_a_path_in_the_filename_cannot_escape_the_uploads_directory():
    with client_for() as (client, services):
        response = post_upload(client, "..\\..\\evil/../Spec.docx", docx_bytes())
        job = client.get(f"/api/jobs/{response.json()['job_id']}").json()
    assert response.status_code == 202 and job['document_name'] == 'Spec.docx'
    assert all(Path(services.uploads_dir).resolve() in p.resolve().parents for p in stored_files(services))


def test_the_file_is_removed_if_the_job_cannot_be_queued():
    async def refuse(*args, **kwargs):
        raise RuntimeError("queue is down")

    original = jobs.enqueue_process
    jobs.enqueue_process = refuse
    try:
        services = make_services()
        previous = jobs.set_services(services)
        try:
            with jobs.app.replace_connector(InMemoryConnector()):
                with TestClient(create_app(services, serve_frontend=False), raise_server_exceptions=False) as client:
                    sign_in(client)
                    response = post_upload(client, "a.docx", docx_bytes())
        finally:
            jobs.set_services(previous)
    finally:
        jobs.enqueue_process = original

    assert response.status_code == 500
    assert stored_files(services) == []             # nothing would ever read or delete it


def test_upload_then_worker_then_match_end_to_end():
    """The whole flow through the API: upload, extract and store, follow the match job."""
    with client_for() as (client, services):
        # force=true: 'Doc.docx' is already stored in the fake repository, and we want it read.
        upload = post_upload(client, "Doc.docx", docx_bytes(), mode='match', force=True).json()
        run_worker(jobs.QUEUE_EXTRACT)

        job = client.get(f"/api/jobs/{upload['job_id']}").json()
        result = client.get(f"/api/jobs/{upload['job_id']}/result").json()
        assert job['status'] == 'succeeded' and job['stage'] == 'storing'
        assert result['extracted'] >= 4 and result['document'] == {'id': 7, 'name': 'Doc.docx'}
        kept = services.files.get('Doc.docx')                     # the Word file stays, for the download
        assert kept and stored_files(services) == [Path(services.uploads_dir) / kept]

        run_match_worker()
        match = client.get(f"/api/jobs/{result['match_job_id']}/result").json()

    assert match['document'] == {'id': 7, 'name': 'Doc.docx'}
    assert match['counts']['total'] == 3                        # the match job reads the stored rows


# --------------------------------------------------------------------------- #
# The customer's Word file with the responses written into it
# --------------------------------------------------------------------------- #
PANEL = "The control panel shall be located outside the processing room."
PAN = "Parts in contact with the product shall be made of SS 316L."


def keep_a_word_file(services, with_response=True):
    """Doc.docx as a kept Word file holding two requirements, one of them answered."""
    from docx import Document
    services.repository.ROWS = {'Doc.docx': [
        {'id': 7, 'requirement': PAN, 'comments': None, 'category': 'x', 'priority': 'x',
         'extraction_type': 'x'},
        {'id': 8, 'requirement': PANEL, 'comments': None, 'category': 'x', 'priority': 'x',
         'extraction_type': 'x'}]}
    folder = Path(services.uploads_dir) / "kept"
    folder.mkdir()
    doc = Document()
    doc.add_paragraph(PAN)
    doc.add_paragraph(PANEL)
    doc.save(folder / "source.docx")
    services.files.save('Doc.docx', "kept/source.docx")
    if with_response:
        services.responses.save(7, 7, "Complied.", "Om", 0)


def test_the_download_says_so_when_the_word_file_was_not_kept():
    with client_for() as (client, _):
        body = client.get("/api/documents/7/word-export").json()
        file = client.get("/api/documents/7/word-export/file")
    assert body['available'] is False and 'Upload it again' in body['message']
    assert file.status_code == 409


def test_the_download_reports_what_it_would_do_before_it_does_it():
    with client_for() as (client, services):
        keep_a_word_file(services)
        services.responses.save(7, 8, "Panel is in the technical area.", "Om", 0)
        services.repository.ROWS['Doc.docx'][1]['requirement'] = "A sentence that is nowhere in the file."
        body = client.get("/api/documents/7/word-export").json()

    assert body['available'] and body['responses'] == 2 and body['as_comments'] == 1
    assert body['unplaced'] == [{'requirement_id': 8, 'reason': 'Not found in the Word file.',
                                 'text': "A sentence that is nowhere in the file."}]


def test_the_download_is_the_customers_file_with_the_response_in_it():
    from docx import Document
    import io
    with client_for() as (client, services):
        keep_a_word_file(services)
        response = client.get("/api/documents/7/word-export/file")
        refused = client.get("/api/documents/7/word-export/file?style=unknown")

    assert response.status_code == 200 and refused.status_code == 422
    assert response.headers['content-type'].startswith('application/vnd.openxmlformats')
    assert 'Doc - with responses.docx' in response.headers['content-disposition']
    assert response.headers['cache-control'] == 'no-store'
    assert 'content-encoding' not in response.headers        # a Word file is a zip already
    comments = [(c.author, c.text) for c in Document(io.BytesIO(response.content)).comments]
    assert comments == [("Om", "Complied.")]


def test_the_preview_reads_the_word_file_once_until_a_response_changes():
    from utils import docx_responses
    reads = []
    original = docx_responses.preview
    docx_responses.preview = lambda *args: reads.append(1) or original(*args)
    try:
        with client_for() as (client, services):
            keep_a_word_file(services)
            first = client.get("/api/documents/7/word-export").json()
            assert client.get("/api/documents/7/word-export").json() == first and len(reads) == 1
            client.get("/api/documents/7/word-export?style=comments")
            assert len(reads) == 2                                # another style is another answer
            services.responses.save(7, 8, "In the technical area.", "Om", 0)
            assert client.get("/api/documents/7/word-export").json()['responses'] == 2
            assert len(reads) == 3
    finally:
        docx_responses.preview = original


def test_a_kept_file_that_has_gone_missing_is_not_a_server_error():
    with client_for() as (client, services):
        keep_a_word_file(services)
        (Path(services.uploads_dir) / "kept" / "source.docx").unlink()
        body = client.get("/api/documents/7/word-export").json()
    assert body['available'] is False


def test_a_picture_of_the_word_file_is_shown_beside_its_text():
    import io
    from docx import Document
    from PIL import Image
    from utils.docx_pictures import all_pictures
    with client_for() as (client, services):
        keep_a_word_file(services)
        path = Path(services.uploads_dir) / "kept" / "source.docx"
        drawn = io.BytesIO()
        Image.new("RGB", (80, 40), "green").save(drawn, "JPEG")
        doc = Document(str(path))
        doc.add_paragraph().add_run().add_picture(drawn)
        doc.save(str(path))
        key = all_pictures(path.read_bytes())[0].key
        comment = {"comment_text": "As drawn", "author": "Glatt", "comment_type": "vendor_response",
                   "pictures": [key], "from_picture": False}
        services.repository.ROWS['Doc.docx'][0].update(
            pictures=[key], from_picture=True, comments=json.dumps({"comments": [comment]}))

        rows = client.get("/api/documents/7/requirements").json()
        shown = client.get(f"/api/documents/7/pictures/{key}")
        unknown = client.get(f"/api/documents/7/pictures/{'0' * 32}")
        malformed = client.get("/api/documents/7/pictures/source.docx")
        path.unlink()
        gone = client.get(f"/api/documents/7/pictures/{key}")

    assert rows[0]['picture'] == {'document_id': 7, 'keys': [key], 'read': True}
    assert rows[0]['comments'][0]['picture'] == {'document_id': 7, 'keys': [key], 'read': False}
    assert rows[1]['picture'] is None
    assert shown.status_code == 200 and shown.headers['content-type'] == 'image/png'
    assert shown.headers['cache-control'] == 'no-store'
    assert Image.open(io.BytesIO(shown.content)).size == (80, 40)
    assert (unknown.status_code, malformed.status_code, gone.status_code) == (404, 422, 404)


# --------------------------------------------------------------------------- #
# Serving the built frontend
# --------------------------------------------------------------------------- #
@contextmanager
def frontend_client(build=True):
    """A client for an app that also serves a (fake) built frontend. Yields (client, root)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "dist"
        if build:
            (root / "assets").mkdir(parents=True)
            (root / "index.html").write_text("<!doctype html><title>shell</title>")
            (root / "assets" / "app-abc123.js").write_text("console.log('bundle')")
            (root / "glatt-logo.png").write_bytes(b"\x89PNG fake")
        (Path(tmp) / "secret.txt").write_text("do not serve me")
        services = make_services()
        previous = jobs.set_services(services)
        try:
            with jobs.app.replace_connector(InMemoryConnector()):
                with TestClient(create_app(services, frontend_dir=root)) as client:
                    sign_in(client)
                    yield client, root
        finally:
            jobs.set_services(previous)


def test_the_built_app_is_served_at_the_root():
    with frontend_client() as (client, _):
        response = client.get("/")
    assert response.status_code == 200 and "<title>shell</title>" in response.text
    assert response.headers["cache-control"] == "no-cache"           # it names the current bundles


def test_a_deep_link_gets_the_app_so_a_refresh_on_a_job_page_works():
    with frontend_client() as (client, _):
        for path in ("/jobs/15", "/documents", "/documents/5113", "/nowhere/at/all"):
            response = client.get(path)
            assert response.status_code == 200 and "<title>shell</title>" in response.text, path


def test_bundles_and_other_real_files_are_served_as_themselves():
    with frontend_client() as (client, _):
        assert client.get("/assets/app-abc123.js").text == "console.log('bundle')"
        assert client.get("/glatt-logo.png").content == b"\x89PNG fake"


def test_browsers_may_keep_the_hashed_bundles_but_not_a_missing_one():
    with frontend_client() as (client, _):
        bundle = client.get("/assets/app-abc123.js")
        unchanged = client.get("/assets/app-abc123.js",
                               headers={"If-None-Match": bundle.headers["etag"]})
        missing = client.get("/assets/app-old.js")
        logo = client.get("/glatt-logo.png")
    assert bundle.headers["cache-control"] == "public, max-age=31536000, immutable"
    assert unchanged.status_code == 304 and "immutable" in unchanged.headers["cache-control"]
    assert missing.status_code == 404 and "cache-control" not in missing.headers
    assert "cache-control" not in logo.headers             # its name does not change with its content


def test_large_answers_are_compressed_and_still_carry_the_safety_headers():
    script = "console.log('bundle');" * 500
    with frontend_client() as (client, root):
        (root / "assets" / "big-abc123.js").write_text(script)
        packed = client.get("/assets/big-abc123.js", headers={"Accept-Encoding": "gzip"})
        plain = client.get("/assets/big-abc123.js", headers={"Accept-Encoding": "identity"})
        small = client.get("/api/health", headers={"Accept-Encoding": "gzip"})
    assert packed.headers["content-encoding"] == "gzip" and packed.text == script
    assert packed.headers["x-content-type-options"] == "nosniff"
    assert "content-encoding" not in plain.headers and plain.text == script
    assert "content-encoding" not in small.headers


def test_the_api_still_answers_json_and_an_unknown_api_path_is_a_json_404():
    with frontend_client() as (client, _):
        assert client.get("/api/health").json()["status"] == "ok"
        missing = client.get("/api/does-not-exist")
        assert missing.status_code == 404 and missing.json() == {"detail": "Not found"}
        assert client.get("/api").status_code == 404


def test_files_outside_the_build_folder_cannot_be_read():
    with frontend_client() as (client, _):
        for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt"):
            response = client.get(path)
            assert "do not serve me" not in response.text, path


# --------------------------------------------------------------------------- #
# Other websites
# --------------------------------------------------------------------------- #
def test_a_page_on_another_site_cannot_queue_work():
    with client_for() as (client, services):
        evil = {'Origin': 'http://evil.example'}
        post = client.post("/api/documents/7/match", headers=evil)
        upload = client.post("/api/documents", headers=evil,
                             files={"file": ("a.docx", docx_bytes(), "application/octet-stream")})
        queued = client.get("/api/jobs").json()
    assert post.status_code == 403 and upload.status_code == 403
    assert post.json()['detail'].startswith("Cross-site")
    assert queued == []                              # nothing was queued behind the refusal
    assert stored_files(services) == []              # and nothing was written to disk


def test_the_apps_own_pages_and_tools_without_an_origin_are_let_through():
    with client_for() as (client, _):
        same_site = client.post("/api/documents/7/match", headers={'Origin': 'http://testserver'})
        no_origin = client.post("/api/documents/7/match")
        reading = client.get("/api/documents", headers={'Origin': 'http://evil.example'})
    assert same_site.status_code == 202 and no_origin.status_code == 202
    assert reading.status_code == 200      # reading is the browser's own cross-site rule to enforce


def test_a_page_on_another_site_cannot_watch_a_document_live():
    from starlette.websockets import WebSocketDisconnect
    with client_for() as (client, _):
        try:
            with client.websocket_connect("/api/documents/7/live",
                                          headers={'Origin': 'http://evil.example'}) as socket:
                socket.receive_json()
            refused = False
        except WebSocketDisconnect:
            refused = True
        assert refused
        with client.websocket_connect("/api/documents/7/live",
                                      headers={'Origin': 'http://testserver'}):
            pass                                     # the app's own page connects as before


def test_a_name_somebody_else_could_point_here_is_refused():
    """DNS rebinding: a stranger's domain resolving to this computer must not be able to read."""
    with client_for() as (client, _):
        forged = {'Host': 'evil.example:8000', 'Origin': 'http://evil.example:8000'}
        reading = client.get("/api/documents", headers=forged)
        queuing = client.post("/api/documents/7/match", headers=forged)
        try:
            with client.websocket_connect("/api/documents/7/live", headers=forged) as socket:
                socket.receive_json()
            watched = True
        except WebSocketDisconnect:
            watched = False
    assert reading.status_code == 400 and queuing.status_code == 400 and not watched


def test_this_computers_own_names_and_addresses_are_answered():
    with client_for() as (client, _):
        for host in ('localhost:8000', '127.0.0.1:8000', '[::1]:8000', '192.168.1.20',
                     f'{socket.gethostname()}:8000'):
            assert client.get("/api/health", headers={'Host': host}).status_code == 200, host


def test_every_answer_carries_the_safety_headers():
    with client_for() as (client, _):
        headers = client.get("/api/health").headers
        refused = client.post("/api/documents/7/match", headers={'Origin': 'http://evil.example'})
    for answer in (headers, refused.headers):
        assert answer['x-content-type-options'] == 'nosniff'
        assert answer['x-frame-options'] == 'DENY'
        assert "frame-ancestors 'none'" in answer['content-security-policy']
        assert "default-src 'self'" in answer['content-security-policy']
        # Only the upload page's PDF preview (a blob: address it made) may be framed.
        assert "frame-src blob:" in answer['content-security-policy']
        assert "script-src" not in answer['content-security-policy']


def test_without_a_build_there_is_no_app_and_the_api_still_works():
    with frontend_client(build=False) as (client, _):
        assert client.get("/").status_code == 404
        assert client.get("/api/health").status_code == 200


# --------------------------------------------------------------------------- #
# The API must start light
# --------------------------------------------------------------------------- #
def test_importing_the_api_loads_no_model_library():
    """
    The API process serves requests; models belong to the workers. One stray
    import of the vector store or master database would load the embedding
    model into every API process, so check in a clean interpreter.
    """
    import subprocess
    code = (
        "import os, sys; os.environ.setdefault('POSTGRES_PASSWORD', 'x'); "
        "import api.main, api.routes, utils.jobs, utils.repository, utils.job_store, utils.master_workbook; "
        "heavy = [m for m in ('torch', 'sentence_transformers', 'transformers', 'docling', 'fitz') "
        "if m in sys.modules]; "
        "print(','.join(heavy)); sys.exit(1 if heavy else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=str(Path(__file__).resolve().parents[1]))
    assert result.returncode == 0, f"API import pulled in heavy modules: {result.stdout.strip() or result.stderr[-300:]}"


# --------------------------------------------------------------------------- #
# Verdicts on matches
# --------------------------------------------------------------------------- #
def verdict_item(requirement_id=9, verdict="incorrect", matched="old wording", layer="historical", **extra):
    return {"requirement_id": requirement_id, "verdict": verdict, "layer": layer,
            "matched_requirement": matched, "similarity": 0.9, "match_source": "Old.docx", **extra}


def put_feedback(client, items, author="Asha", document_id=7):
    sign_in(client, author)
    return client.put(f"/api/documents/{document_id}/feedback", json={"items": items})


def test_a_verdict_is_saved_and_listed_for_its_document():
    with client_for() as (client, _):
        saved = put_feedback(client, [verdict_item(9), verdict_item(7, "correct", "master wording", "master")])
        listed = client.get("/api/documents/7/feedback").json()
    assert saved.status_code == 200 and len(saved.json()) == 2
    assert {(v['requirement_id'], v['verdict'], v['layer'], v['author']) for v in listed} == {
        (9, 'incorrect', 'historical', 'Asha'), (7, 'correct', 'master', 'Asha')}


def test_changing_your_mind_replaces_the_current_verdict_and_withdrawing_removes_it():
    with client_for() as (client, services):
        put_feedback(client, [verdict_item(9, "incorrect")])
        put_feedback(client, [verdict_item(9, "correct")], author="Ben")
        assert [(v['verdict'], v['author']) for v in client.get("/api/documents/7/feedback").json()] == [("correct", "Ben")]
        put_feedback(client, [verdict_item(9, "cleared")])
        assert client.get("/api/documents/7/feedback").json() == []
        assert len(services.feedback._rows) == 3                  # the record keeps every word


def test_a_requirement_from_another_document_is_refused_and_nothing_is_saved():
    with client_for() as (client, services):
        response = put_feedback(client, [verdict_item(9), verdict_item(20)])      # 20 belongs to Other.docx
        assert response.status_code == 404 and "20" in response.json()['detail']
        assert services.feedback._rows == []


def test_unknown_documents_and_bad_verdicts_are_refused():
    with client_for() as (client, _):
        assert put_feedback(client, [verdict_item()], document_id=999).status_code == 404
        assert client.get("/api/documents/999/feedback").status_code == 404
        assert put_feedback(client, [verdict_item(verdict="maybe")]).status_code == 422
        assert put_feedback(client, [verdict_item(layer="elsewhere")]).status_code == 422
        assert put_feedback(client, [verdict_item(matched="")]).status_code == 422
        assert put_feedback(client, []).status_code == 422
        assert put_feedback(client, [verdict_item(similarity=1.5)]).status_code == 422


def test_a_verdict_carries_the_signed_in_name_whatever_the_request_claims():
    with client_for() as (client, services):
        client.put("/api/documents/7/feedback", json={"items": [verdict_item()], "author": "Ben"})
        assert services.feedback._rows[0]['author'] == "Asha"


def test_the_stored_row_keeps_what_was_judged_and_the_requirement_s_vector():
    with client_for() as (client, services):
        put_feedback(client, [verdict_item(9, "correct", "Old wording.", comments="the old answer")])
        row = services.feedback._rows[0]
    assert (row['requirement_text'], row['requirement_key'], row['matched_key']) == ('C', 'c', 'oldwording')
    assert row['requirement_vector'] == [1.0, 9.0, 0.0] and row['matched_comments'] == 'the old answer'
    assert (row['document_id'], row['document_name']) == (7, 'Doc.docx')


def test_the_summary_counts_verdicts_and_reports_the_threshold_in_use():
    with client_for() as (client, _):
        put_feedback(client, [verdict_item(9, "incorrect"), verdict_item(8, "correct", "other")])
        summary = client.get("/api/feedback/summary").json()
    assert (summary['total'], summary['correct'], summary['incorrect']) == (2, 1, 1)
    assert summary['learned_threshold'] is None and summary['threshold_in_use'] == summary['base_threshold']


def test_a_wrong_verdict_changes_the_next_match_end_to_end():
    with client_for() as (client, _):
        before = client.post("/api/documents/7/match").json()['job_id']
        run_match_worker()
        assert [r['requirement'] for r in client.get(f"/api/jobs/{before}/result").json()['historical']] == ['C']

        put_feedback(client, [verdict_item(9, "incorrect", "old wording")])
        after = client.post("/api/documents/7/match").json()['job_id']
        run_match_worker()
        result = client.get(f"/api/jobs/{after}/result").json()

    assert result['counts'] == {'total': 3, 'deviation': 1, 'historical': 0, 'no_match': 2}
    assert 'C' in [r['requirement'] for r in result['no_match']]
    assert result['learning']['verdicts'] == 1 and result['learning']['candidates_excluded'] == 1


def test_a_confirmed_verdict_is_applied_end_to_end_and_marks_the_row():
    with client_for() as (client, _):
        put_feedback(client, [verdict_item(8, "correct", "a match the library never returns", comments="we comply")])
        job_id = client.post("/api/documents/7/match").json()['job_id']
        run_match_worker()
        result = client.get(f"/api/jobs/{job_id}/result").json()
    row = next(r for r in result['historical'] if r['requirement'] == 'B')
    assert (row['matched_requirement'], row['feedback'], row['comments']) == (
        'a match the library never returns', 'confirmed', 'we comply')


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

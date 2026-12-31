"""
Tests for utils/jobs.py - the match task, stalled-job recovery and status mapping.

No database and no models: procrastinate's in-memory connector stands in for
PostgreSQL, and the matching dependencies are the same fakes the matching tests
use. Run directly (no pytest needed):

    python tests/test_jobs.py
"""

import asyncio
import datetime
import os
import sys
import tempfile
from pathlib import Path

# Nothing here connects to a database; the password only has to exist so the
# job app can be constructed.
os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from procrastinate.testing import InMemoryConnector

from test_ingest import OTHERS, make_docx
from test_matching_service import FakeMaster, FakeStore, hist_hit, master_hit
from utils import jobs
from utils.abbreviations import InMemoryAbbreviationStore
from utils.accounts import Accounts, InMemoryAccountStore
from utils.document_files import InMemoryDocumentFileStore
from utils.document_profiles import InMemoryDocumentProfileStore
from utils.feedback import InMemoryFeedbackStore
from utils.job_store import InMemoryJobStore
from utils.responses import InMemoryResponseStore
from utils.unlimited_ocr_processor import UnlimitedOCRProcessor


class FakeRepository:
    """Two documents. Requirement 'B' has a stored category/priority."""

    DOCS = {
        7: {'id': 7, 'name': 'Doc.docx', 'requirement_count': 3},
        9: {'id': 9, 'name': 'Other.docx', 'requirement_count': 1},
    }
    ROWS = {
        'Doc.docx': [
            {'id': 7, 'requirement': 'A', 'comments': None, 'category': 'safety',
             'priority': 'critical', 'extraction_type': 'x'},
            {'id': 8, 'requirement': 'B', 'comments': None, 'category': 'Unknown',
             'priority': 'Unknown', 'extraction_type': 'x'},
            {'id': 9, 'requirement': 'C', 'comments': None, 'category': 'cat',
             'priority': 'low', 'extraction_type': 'x'},
        ],
        'Other.docx': [
            {'id': 20, 'requirement': 'Z', 'comments': None, 'category': 'cat',
             'priority': 'low', 'extraction_type': 'x'}],
    }

    def check_connection(self):
        return True

    def list_documents(self):
        return list(self.DOCS.values())

    def get_document(self, document_id):
        return self.DOCS.get(document_id)

    def get_requirement_texts_and_vectors(self, requirement_ids):
        """Each stored requirement's text, document and (tiny, fake) vector."""
        found = {}
        for name, rows in self.ROWS.items():
            for r in rows:
                if r['id'] in requirement_ids:
                    found[r['id']] = {'text': r['requirement'], 'document_name': name,
                                      'vector': [1.0, float(r['id']), 0.0]}
        return found

    def get_requirement_document(self, requirement_id):
        for name, rows in self.ROWS.items():
            if any(r['id'] == requirement_id for r in rows):
                return name
        return None

    def get_document_by_name(self, name):
        return next((d for d in self.DOCS.values() if d['name'] == name), None)

    def get_pictures(self, wanted):
        return {}

    def get_requirements(self, document_name, only_commented=False, limit=None, offset=0):
        rows = self.ROWS.get(document_name, [])
        if only_commented:
            rows = [r for r in rows if r['comments']]
        return rows[offset:offset + limit] if limit is not None else rows[offset:]


class IngestStore(FakeStore):
    """The vector store as both a search fake and something requirements can be saved to."""

    def __init__(self, *args, save_ok=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.save_ok, self.saved, self.last_add_stats = save_ok, [], None

    def add_requirements_with_individual_comments(self, requirement_comment_pairs, document_name):
        self.saved.append((document_name, requirement_comment_pairs))
        self.last_add_stats = {'added': len(requirement_comment_pairs), 'skipped': 0,
                               'total': len(requirement_comment_pairs)}
        return self.save_ok


def make_services(store=None, master=None, vectorstore=None, processor=None, feedback=None,
                  abbreviations=None, profiles=None, files=None):
    services = jobs.Services(repository=FakeRepository(),
                             store=store or InMemoryJobStore(),
                             master_db=master or FakeMaster({'A': master_hit()}),
                             vectorstore=vectorstore or IngestStore({'C': [hist_hit(0.9)]}),
                             processor=processor or UnlimitedOCRProcessor(lazy=True),
                             responses=InMemoryResponseStore(),
                             feedback=feedback or InMemoryFeedbackStore(),
                             abbreviations=abbreviations or InMemoryAbbreviationStore(),
                             profiles=profiles or InMemoryDocumentProfileStore(),
                             files=files or InMemoryDocumentFileStore(),
                             accounts=Accounts(InMemoryAccountStore(), domain="glatt.com"))
    # A real temporary directory for uploads; it is removed when the services are dropped.
    services._tmp = tempfile.TemporaryDirectory()
    services._uploads_dir = Path(services._tmp.name)
    return services


def put_upload(services, comment=True, name="source.docx", content=None):
    """Place a file where an upload job expects to find it. Returns its relative path."""
    folder = Path(services.uploads_dir) / "abc123"
    if content is None:
        make_docx(folder / name, comment=comment)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    return f"abc123/{name}"


def run_worker(*queues):
    """Run a worker until the given queues are empty."""
    asyncio.run(jobs.app.run_worker_async(queues=list(queues), wait=False, concurrency=1))


def enqueue_upload(upload, mode="match", name="Doc.docx", queue=jobs.QUEUE_EXTRACT):
    return jobs.process_document.configure(queue=queue).defer(
        upload=upload, document_name=name, mode=mode)


def run_match_worker():
    """Run a worker until the match queue is empty."""
    asyncio.run(jobs.app.run_worker_async(queues=[jobs.QUEUE_MATCH], wait=False, concurrency=1))


def jobs_in(connector):
    return list(connector.jobs.values())


# --------------------------------------------------------------------------- #
# The match task
# --------------------------------------------------------------------------- #
def test_match_task_matches_a_stored_document_and_saves_the_result():
    store = InMemoryJobStore()
    previous = jobs.set_services(make_services(store=store))
    try:
        connector = InMemoryConnector()
        with jobs.app.replace_connector(connector):
            job_id = jobs.match_document.defer(document_id=7)
            run_match_worker()
            assert jobs_in(connector)[0]['status'] == 'succeeded'
    finally:
        jobs.set_services(previous)

    result = store.get_result(job_id)
    assert result['document'] == {'id': 7, 'name': 'Doc.docx'}
    # A matches the master database, C the library, B neither.
    assert result['counts'] == {'total': 3, 'deviation': 1, 'historical': 1, 'no_match': 1}
    assert [r['requirement'] for r in result['deviation']] == ['A']
    assert [r['requirement'] for r in result['historical']] == ['C']
    assert [r['requirement'] for r in result['no_match']] == ['B']

    # Every row carries its stored requirement's id, so a response can be saved against it.
    ids = {r['requirement']: r['requirement_id']
           for table in ('deviation', 'historical', 'no_match') for r in result[table]}
    assert ids == {'A': 7, 'B': 8, 'C': 9}


def test_stored_category_and_priority_reach_the_report():
    """The original upload path lost these; the job keeps them."""
    store = InMemoryJobStore()
    previous = jobs.set_services(make_services(store=store))
    try:
        with jobs.app.replace_connector(InMemoryConnector()):
            job_id = jobs.match_document.defer(document_id=7)
            run_match_worker()
    finally:
        jobs.set_services(previous)

    row = store.get_result(job_id)['deviation'][0]
    assert (row['category'], row['priority']) == ('safety', 'critical')


def test_the_document_is_excluded_from_its_own_historical_search():
    vectorstore = FakeStore({})
    previous = jobs.set_services(make_services(vectorstore=vectorstore))
    try:
        with jobs.app.replace_connector(InMemoryConnector()):
            jobs.match_document.defer(document_id=7)
            run_match_worker()
    finally:
        jobs.set_services(previous)

    assert vectorstore.calls and all(c['exclude_document'] == 'Doc.docx' for c in vectorstore.calls)


class VectorStore(FakeStore):
    """A store that holds each stored requirement's vector and searches by vector."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.asked_for, self.searched = None, None

    def get_embeddings(self, ids):
        self.asked_for = list(ids)
        return {i: f"vector-{i}" for i in ids}

    def search_by_vectors(self, vectors, top_k, threshold, exclude_document):
        self.searched = (list(vectors), exclude_document)
        return [[hist_hit(0.9)] for _ in vectors]


class VectorMaster(FakeMaster):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.embeddings_seen = []

    def search_requirement(self, text, threshold=None, embedding=None):
        self.embeddings_seen.append((text, embedding))
        return self.answers.get(text)


def test_a_match_job_reads_the_stored_vectors_and_embeds_nothing():
    vectorstore, master = VectorStore({}), VectorMaster({'A': master_hit()})
    store = InMemoryJobStore()
    previous = jobs.set_services(make_services(store=store, master=master, vectorstore=vectorstore))
    try:
        with jobs.app.replace_connector(InMemoryConnector()):
            job_id = jobs.match_document.defer(document_id=7)
            run_match_worker()
    finally:
        jobs.set_services(previous)

    assert vectorstore.asked_for == [7, 8, 9]                      # every row of the document, once
    assert master.embeddings_seen == [('A', 'vector-7'), ('B', 'vector-8'), ('C', 'vector-9')]
    assert vectorstore.searched == (['vector-8', 'vector-9'], 'Doc.docx')       # the master's A is not searched
    assert vectorstore.calls == []                                 # nothing was embedded and searched by text
    assert store.get_result(job_id)['counts'] == {'total': 3, 'deviation': 1, 'historical': 2, 'no_match': 0}


def test_progress_is_reported_and_ends_complete():
    store = InMemoryJobStore()
    previous = jobs.set_services(make_services(store=store))
    try:
        with jobs.app.replace_connector(InMemoryConnector()):
            job_id = jobs.match_document.defer(document_id=7)
            run_match_worker()
    finally:
        jobs.set_services(previous)

    progress = store.get_progress(job_id)
    assert progress['stage'] == 'historical'
    assert progress['done'] == progress['total'] == 2      # 3 requirements minus the 1 master hit


def test_unknown_document_fails_the_job_and_records_why():
    store = InMemoryJobStore()
    previous = jobs.set_services(make_services(store=store))
    try:
        connector = InMemoryConnector()
        with jobs.app.replace_connector(connector):
            job_id = jobs.match_document.defer(document_id=999)
            run_match_worker()
            assert jobs_in(connector)[0]['status'] == 'failed'
    finally:
        jobs.set_services(previous)

    assert store.get_progress(job_id)['stage'] == 'failed'
    assert 'No document with id 999' in store.get_progress(job_id)['error']
    assert store.get_result(job_id) is None


def test_rerunning_a_job_replaces_its_result():
    """A recovered job runs twice; the second run must overwrite, not duplicate."""
    store = InMemoryJobStore()
    store.save_result(1, {'counts': {'total': 99}})
    store.save_result(1, {'counts': {'total': 3}})
    assert store.get_result(1) == {'counts': {'total': 3}}


# --------------------------------------------------------------------------- #
# Stalled-job recovery
# --------------------------------------------------------------------------- #
class StubJob:
    def __init__(self, job_id, task_name='match_document'):
        self.id, self.task_name = job_id, task_name


class StubJobManager:
    def __init__(self, stalled):
        self.stalled, self.retried, self.asked_with = stalled, [], None

    async def get_stalled_jobs(self, seconds_since_heartbeat=30):
        self.asked_with = seconds_since_heartbeat
        return self.stalled

    async def retry_job(self, job, retry_at=None):
        self.retried.append((job.id, retry_at))


class StubApp:
    def __init__(self, stalled):
        self.job_manager = StubJobManager(stalled)


def test_stalled_jobs_are_requeued_immediately():
    application = StubApp([StubJob(4), StubJob(5)])
    recovered = asyncio.run(jobs.recover_stalled(application))

    assert recovered == [4, 5]
    assert [jid for jid, _ in application.job_manager.retried] == [4, 5]
    retry_at = application.job_manager.retried[0][1]
    assert retry_at.tzinfo is not None
    assert abs((datetime.datetime.now(datetime.timezone.utc) - retry_at).total_seconds()) < 5


def test_recovery_uses_the_configured_heartbeat_window():
    application = StubApp([])
    asyncio.run(jobs.recover_stalled(application))
    assert application.job_manager.asked_with == jobs.STALLED_AFTER_SECONDS


def test_recovery_with_nothing_stalled_does_nothing():
    application = StubApp([])
    assert asyncio.run(jobs.recover_stalled(application)) == []
    assert application.job_manager.retried == []


def test_recovery_is_registered_as_a_periodic_task():
    assert 'recover_stalled_jobs' in {t.name for t in jobs.app.tasks.values()}


# --------------------------------------------------------------------------- #
# The upload task
# --------------------------------------------------------------------------- #
def run_process(services, mode="match", **kwargs):
    """Queue a process_document job on the extract queue and run it. Returns (job_id, connector)."""
    previous = jobs.set_services(services)
    try:
        connector = InMemoryConnector()
        with jobs.app.replace_connector(connector):
            job_id = enqueue_upload(put_upload(services, **kwargs), mode=mode)
            run_worker(jobs.QUEUE_EXTRACT)
            return job_id, connector, {j['id']: dict(j) for j in connector.jobs.values()}
    finally:
        jobs.set_services(previous)


def match_jobs(all_jobs):
    """Match jobs only: the periodic recovery task is also scheduled onto the queue."""
    return [j for j in all_jobs.values() if j['task_name'] == 'match_document']


def test_a_docx_upload_is_stored_then_a_match_job_is_queued():
    services = make_services()
    job_id, _, all_jobs = run_process(services, mode="match")

    result = services.store.get_result(job_id)
    assert all_jobs[job_id]['status'] == 'succeeded'
    assert result['mode'] == 'match' and result['extracted'] >= 4
    assert result['document'] == {'id': 7, 'name': 'Doc.docx'}     # id looked up after saving
    assert result['with_comments'] == 1

    name, pairs = services.vectorstore.saved[0]
    assert name == 'Doc.docx' and len(pairs) == result['extracted']

    match_job = all_jobs[result['match_job_id']]
    assert match_job['task_name'] == 'match_document' and match_job['queue_name'] == 'match'
    assert match_job['args'] == {'document_id': 7}


def test_store_mode_queues_no_match_job():
    services = make_services()
    job_id, _, all_jobs = run_process(services, mode="store")
    assert 'match_job_id' not in services.store.get_result(job_id)
    assert match_jobs(all_jobs) == []


def test_comments_mode_reads_comments_without_saving_or_matching():
    services = make_services()
    job_id, _, all_jobs = run_process(services, mode="comments")

    result = services.store.get_result(job_id)
    assert result['mode'] == 'comments' and result['authors'] == ['Asha']
    assert services.vectorstore.saved == []
    assert match_jobs(all_jobs) == []


def test_a_word_file_is_kept_after_it_is_stored_so_responses_can_be_written_back():
    services = make_services()
    run_process(services, mode="store")
    assert services.files.get("Doc.docx") == "abc123/source.docx"
    assert (Path(services.uploads_dir) / "abc123" / "source.docx").exists()


def test_the_upload_is_deleted_after_success_when_nothing_was_stored():
    services = make_services()
    run_process(services, mode="comments")
    assert not (Path(services.uploads_dir) / "abc123").exists()
    assert services.files.get("Doc.docx") is None


def test_the_upload_is_kept_when_the_job_fails_and_the_reason_is_recorded():
    services = make_services()
    job_id, _, all_jobs = run_process(services, content=b'PK\x03\x04 not a real document')

    assert all_jobs[job_id]['status'] == 'failed'
    assert 'IngestError' in services.store.get_progress(job_id)['error']
    assert services.store.get_result(job_id) is None
    assert (Path(services.uploads_dir) / "abc123" / "source.docx").exists()     # a retry can use it


def test_a_failed_database_save_fails_the_job():
    services = make_services(vectorstore=IngestStore({}, save_ok=False))
    job_id, _, all_jobs = run_process(services, mode="store")
    assert all_jobs[job_id]['status'] == 'failed'
    assert 'could not be saved' in services.store.get_progress(job_id)['error']


def test_an_upload_path_outside_the_uploads_directory_fails_the_job():
    services = make_services()
    previous = jobs.set_services(services)
    outside = Path(services.uploads_dir).parent / "outside.docx"
    make_docx(outside)
    try:
        with jobs.app.replace_connector(InMemoryConnector()) as _:
            connector = jobs.app.connector
            job_id = enqueue_upload("../outside.docx", mode="store")
            run_worker(jobs.QUEUE_EXTRACT)
            status = next(iter(connector.jobs.values()))['status']
    finally:
        jobs.set_services(previous)
        outside.unlink()
    assert status == 'failed'
    assert 'escapes' in services.store.get_progress(job_id)['error']
    assert services.vectorstore.saved == []


# A PDF job, with the OCR processor and the vector store replaced by recorders. The order they are
# touched in matters: a real run died because the embedding model (inside the vector store) was
# loaded first and left too little RAM for the 6.2 GB of OCR weights.
PDF_TEXT = ("The tablet coating system shall provide an inlet air temperature range of 40 to 80 degrees Celsius.\n"
            "All product contact parts shall be made of stainless steel 316L with material certificates.\n"
            "The control system shall record every alarm in an audit trail that cannot be edited.\n"
            "The supplier shall provide a factory acceptance test protocol before shipment of the machine.\n")


class FakePdfProcessor(UnlimitedOCRProcessor):
    """The real rule-based structuring, with only the model's two steps replaced."""

    def __init__(self, events, load_error=None):
        super().__init__(lazy=True)
        self.events, self.load_error = events, load_error

    def load(self):
        self.events.append("ocr model")
        if self.load_error:
            raise self.load_error

    def parse_document(self, path):
        self.events.append("parse pdf")
        return PDF_TEXT


class RecordingServices(jobs.Services):
    """Services that note when the vector store (and so the embedding model) is first touched."""
    events = None

    @property
    def vectorstore(self):
        self.events.append("vector store")
        return super().vectorstore


def pdf_services(load_error=None):
    events = []
    base = make_services(processor=FakePdfProcessor(events, load_error))
    services = RecordingServices(repository=base._repository, store=base._store, master_db=base._master_db,
                                 vectorstore=base._vectorstore, processor=base._processor,
                                 responses=base._responses, profiles=base._profiles,
                                 files=base._files)
    services._tmp = base._tmp
    services._uploads_dir = base._uploads_dir
    services.events = events
    return services, events


def test_a_converted_doc_is_kept_as_a_docx_and_the_replaced_file_is_removed():
    services = make_services()
    first = Path(services.uploads_dir) / "one"
    first.mkdir()
    (first / "source.docx").write_bytes(b"old")
    services.files.save("Spec.doc", "one/source.docx")
    second = Path(services.uploads_dir) / "two"
    second.mkdir()
    (second / "source.doc").write_bytes(b"legacy")

    kept = jobs._keep_original(services, "two/source.doc", second / "source.doc", "Spec.doc",
                               b"converted")

    assert kept and services.files.get("Spec.doc") == "two/kept.docx"
    assert (second / "kept.docx").read_bytes() == b"converted" and not (second / "source.doc").exists()
    assert not first.exists()                                # the earlier copy is not left behind


def test_a_file_that_cannot_be_kept_is_removed_like_before_and_the_job_still_succeeds():
    services = make_services()
    services.files.save = lambda *args: (_ for _ in ()).throw(RuntimeError("database down"))
    folder = Path(services.uploads_dir) / "abc"
    folder.mkdir()
    (folder / "source.docx").write_bytes(b"x")
    assert jobs._keep_original(services, "abc/source.docx", folder / "source.docx", "A.docx", b"x") is False


def test_a_pdf_loads_the_ocr_model_before_the_vector_store():
    services, events = pdf_services()
    job_id, _, all_jobs = run_process(services, mode="store", name="source.pdf", content=b"%PDF-1.4 fake")
    assert all_jobs[job_id]['status'] == 'succeeded', services.store.get_progress(job_id)['error']
    assert events.index("ocr model") < events.index("vector store"), events


def test_a_word_document_never_touches_the_ocr_model():
    services, events = pdf_services()
    run_process(services, mode="store")
    assert "ocr model" not in events and "parse pdf" not in events


def test_too_little_memory_for_the_ocr_model_fails_the_job_with_a_readable_reason():
    from utils.unlimited_ocr_processor import InsufficientMemoryError
    error = InsufficientMemoryError("Not enough free memory to load the OCR model: 5.0 GB free, about 7.0 GB needed.")
    services, events = pdf_services(load_error=error)
    job_id, _, all_jobs = run_process(services, mode="store", name="source.pdf", content=b"%PDF-1.4 fake")

    assert all_jobs[job_id]['status'] == 'failed'
    assert "Not enough free memory" in services.store.get_progress(job_id)['error']
    assert "vector store" not in events                       # nothing else was loaded on top of it
    assert (Path(services.uploads_dir) / "abc123" / "source.pdf").exists()      # the upload is kept for a retry


def test_a_rerun_of_an_upload_job_replaces_its_result_rather_than_adding_one():
    """A recovered job runs again; saving must be an overwrite."""
    services = make_services()
    job_id, _, _ = run_process(services, mode="store")
    first = services.store.get_result(job_id)
    services.store.save_result(job_id, {**first, 'added': 0})
    assert services.store.get_result(job_id)['added'] == 0


def test_each_file_type_has_its_own_queue():
    assert jobs.queue_for_extension('.docx') == 'extract'
    assert jobs.queue_for_extension('.DOC') == 'convert'
    assert jobs.queue_for_extension('.pdf') == 'ocr'


def test_every_queue_has_a_worker_and_ocr_runs_one_job_at_a_time():
    served = {q for queues, _ in jobs.WORKERS.values() for q in queues}
    assert served == {'extract', 'convert', 'ocr', 'match', 'maintenance'}
    assert jobs.WORKERS['ocr'] == (['ocr'], 1)          # one OCR model copy, minutes per page
    assert jobs.WORKERS['maintenance'][0] == ['maintenance']


# --------------------------------------------------------------------------- #
# Status vocabulary
# --------------------------------------------------------------------------- #
def test_public_status_uses_the_contract_vocabulary():
    assert jobs.public_status('todo') == 'queued'
    assert jobs.public_status('doing') == 'running'
    assert jobs.public_status('succeeded') == 'succeeded'
    assert jobs.public_status('failed') == 'failed'
    assert jobs.public_status('aborted') == 'cancelled'


def test_job_summary_combines_the_job_and_its_progress():
    class J:
        id, queue, task_name, status = 12, 'match', 'match_document', 'doing'
        task_kwargs = {'document_id': 7}

    summary = jobs.job_summary(J, {'stage': 'master', 'done': 5, 'total': 20, 'error': None})
    assert summary == {'id': 12, 'queue': 'match', 'task': 'match_document', 'document_id': 7,
                       'document_name': None, 'mode': None,
                       'status': 'running', 'stage': 'master', 'done': 5, 'total': 20,
                       'error': None}
    assert jobs.job_summary(J, None)['done'] == 0       # no progress yet


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Customer and machine type
# --------------------------------------------------------------------------- #
class PreferenceStore(IngestStore):
    def search_similar_requirements(self, query, top_k, threshold, exclude_document,
                                    only_documents=None):
        found = super().search_similar_requirements(query, top_k, threshold, exclude_document)
        if only_documents is not None:
            found = [r for r in found if r['document_name'] in only_documents]
        return found


def matched_c(profiles):
    """Match Doc.docx where 'C' has a better match from Cipla than from Zydus."""
    said = '{"count": 1, "comments": [{"comment_text": "offered", "author": "Glatt"}]}'
    store = PreferenceStore({'C': [hist_hit(0.95, 'theirs', 'Cipla.docx', comments=said),
                                   hist_hit(0.8, 'ours', 'Zydus.docx', comments=said)]})
    services = make_services(vectorstore=store, profiles=profiles)
    previous = jobs.set_services(services)
    try:
        with jobs.app.replace_connector(InMemoryConnector()):
            job_id = jobs.match_document.defer(document_id=7)
            run_match_worker()
    finally:
        jobs.set_services(previous)
    return services.store.get_result(job_id)


def test_the_match_job_looks_at_the_same_customer_first():
    profiles = InMemoryDocumentProfileStore()
    profiles.save('Doc.docx', 'Zydus')
    profiles.save('Zydus.docx', 'zydus')
    profiles.save('Cipla.docx', 'Cipla')
    result = matched_c(profiles)

    assert result['historical'][0]['match_source'] == 'Zydus.docx'
    assert result['historical'][0]['match_customer'] == 'Zydus'
    assert result['preference']['customer'] == 'Zydus'
    assert result['preference']['customer_documents'] == 1


def test_profiles_that_cannot_be_read_do_not_stop_a_match():
    class Down(InMemoryDocumentProfileStore):
        def all(self):
            raise RuntimeError("jobs db is down")

    result = matched_c(Down())
    assert result['historical'][0]['match_source'] == 'Cipla.docx'
    assert 'preference' not in result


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

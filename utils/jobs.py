"""
Background jobs: the procrastinate app, its tasks, and what they depend on.

Importing this module registers the tasks, so a worker only has to import it.
Importing it does NOT load the embedding model or the master database: those
are created on first use inside a worker (``Services.master_db`` /
``Services.vectorstore``), so the API process stays light.

Queues
------
    extract       read an uploaded .docx (Docling) and store its requirements
    convert       read an uploaded legacy .doc (Word COM, one at a time) and store it
    ocr           read an uploaded PDF with the OCR model (minutes per page) and store it
    match         match a stored document against the master DB and the library
    maintenance   housekeeping, currently stalled-job recovery

The upload queues are separate so a slow scanned PDF never holds up a Word
document. A worker process serves one or more queues (``WORKERS``).

Why recovery is our own task
----------------------------
When a worker dies mid-job, procrastinate leaves the job ``doing`` forever -
even with a healthy worker running. It can *detect* the stall from the worker's
missing heartbeat (``get_stalled_jobs``) but does not requeue it. The periodic
``recover_stalled_jobs`` task does that. A recovered job restarts from the
beginning, so tasks must be safe to run twice: results are upserted, and storing
requirements already skips duplicates.
"""

import datetime
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import procrastinate

from utils.document_profiles import preference_for
from utils.matching_service import match_requirements
from utils.picture_refs import add_match_pictures

logger = logging.getLogger(__name__)

QUEUE_EXTRACT = "extract"
QUEUE_CONVERT = "convert"
QUEUE_OCR = "ocr"
QUEUE_MATCH = "match"
QUEUE_MAINTENANCE = "maintenance"

# Worker processes: name -> (queues served, jobs run at once). Every worker that
# stores requirements or matches holds an embedding model, and the OCR model is
# several GB on its own, so each runs one job at a time; start more processes
# to scale. extract and convert share a worker: both are short.
WORKERS = {
    "ingest": ([QUEUE_EXTRACT, QUEUE_CONVERT], 1),
    "ocr": ([QUEUE_OCR], 1),
    "match": ([QUEUE_MATCH], 1),
    "maintenance": ([QUEUE_MAINTENANCE], 1),
}

# Which queue reads which kind of upload.
_QUEUE_FOR_EXTENSION = {".docx": QUEUE_EXTRACT, ".doc": QUEUE_CONVERT, ".pdf": QUEUE_OCR}


def queue_for_extension(extension: str) -> str:
    return _QUEUE_FOR_EXTENSION[extension.lower()]

# A worker's heartbeat is written every 10 s. 60 s leaves room for a busy
# machine to be late without a healthy job being requeued and run twice.
STALLED_AFTER_SECONDS = 60


def _build_default_app() -> procrastinate.App:
    from utils.db_config import jobs_conninfo
    return procrastinate.App(connector=procrastinate.PsycopgConnector(conninfo=jobs_conninfo()))


app = _build_default_app()


# --------------------------------------------------------------------------- #
# What a task needs
# --------------------------------------------------------------------------- #
class Services:
    """
    Lazily-created collaborators for the tasks and the API.

    ``repository`` and ``store`` are light. ``master_db`` and ``vectorstore``
    each load the embedding model, so only a worker running a match task ever
    touches them. Tests pass fakes to the constructor.
    """

    def __init__(self, repository=None, store=None, master_db=None, vectorstore=None,
                 processor=None, uploads_dir=None, responses=None, master_statistics=None,
                 feedback=None, abbreviations=None, profiles=None, files=None, accounts=None):
        self._repository = repository
        self._accounts = accounts
        self._files = files
        self._profiles = profiles
        self._abbreviations = abbreviations
        self._feedback = feedback
        self._store = store
        self._responses = responses
        self._master_statistics = master_statistics
        self._master_db = master_db
        self._vectorstore = vectorstore
        self._processor = processor
        self._uploads_dir = uploads_dir
        self._master_db_loaded = master_db is not None
        self._vectorstore_loaded = vectorstore is not None

    @property
    def repository(self):
        if self._repository is None:
            from utils.repository import RequirementsRepository
            self._repository = RequirementsRepository()
        return self._repository

    @property
    def store(self):
        if self._store is None:
            from utils.job_store import JobStore
            self._store = JobStore()
        return self._store

    @property
    def master_statistics(self):
        """A function returning the master workbook's row counts. Reads the file, never the model."""
        if self._master_statistics is None:
            from config import MASTER_DB_PATH
            from utils.master_workbook import read_master_statistics
            self._master_statistics = lambda: read_master_statistics(MASTER_DB_PATH)
        return self._master_statistics

    @property
    def responses(self):
        """Reviewers' responses to requirements (see utils/responses.py)."""
        if self._responses is None:
            from utils.responses import ResponseStore
            self._responses = ResponseStore()
        return self._responses

    @property
    def feedback(self):
        """Reviewers' verdicts on matches (see utils/feedback.py)."""
        if self._feedback is None:
            from utils.feedback import FeedbackStore
            self._feedback = FeedbackStore()
        return self._feedback

    @property
    def abbreviations(self):
        """The unique list of short forms from every document (see utils/abbreviations.py)."""
        if self._abbreviations is None:
            from utils.abbreviations import AbbreviationStore
            self._abbreviations = AbbreviationStore()
        return self._abbreviations

    @property
    def profiles(self):
        """Each document's customer and machine types (see utils/document_profiles.py)."""
        if self._profiles is None:
            from utils.document_profiles import DocumentProfileStore
            self._profiles = DocumentProfileStore()
        return self._profiles

    @property
    def files(self):
        """Where each document's original Word file is kept (see utils/document_files.py)."""
        if self._files is None:
            from utils.document_files import DocumentFileStore
            self._files = DocumentFileStore()
        return self._files

    @property
    def accounts(self):
        """Who may sign in (see utils/accounts.py). Only the API uses it."""
        if self._accounts is None:
            from utils.accounts import Accounts
            self._accounts = Accounts()
        return self._accounts

    @property
    def uploads_dir(self):
        if self._uploads_dir is None:
            from config import UPLOADS_DIR
            self._uploads_dir = UPLOADS_DIR
        return self._uploads_dir

    @property
    def processor(self):
        """
        The document processor, built once per worker process. It is lazy: the
        6.2 GB OCR weights load only when a PDF is first parsed, and then stay
        loaded for later jobs instead of reloading for every upload.
        """
        if self._processor is None:
            from utils.unlimited_ocr_processor import build_processor_from_env
            self._processor = build_processor_from_env()
        return self._processor

    @property
    def master_db(self):
        if not self._master_db_loaded:
            from config import MASTER_DB_PATH
            if MASTER_DB_PATH.exists():
                from utils.master_database import MasterDatabase
                self._master_db = MasterDatabase(str(MASTER_DB_PATH))
            else:
                logger.warning("Master database not found at %s; skipping Layer 1", MASTER_DB_PATH)
            self._master_db_loaded = True
        return self._master_db

    @property
    def vectorstore(self):
        if not self._vectorstore_loaded:
            from utils.postgres_vectorstore_gemini import PostgresVectorStoreGemini
            self._vectorstore = PostgresVectorStoreGemini()
            self._vectorstore_loaded = True
        return self._vectorstore


services = Services()


def set_services(new: Services) -> Services:
    """Replace the module's services (tests). Returns the previous ones."""
    global services
    previous, services = services, new
    return previous


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #
def _keep_original(svc, upload: str, path, document_name: str, docx_bytes: bytes) -> bool:
    """
    Keep the Word file, so reviewers' responses can be written back into it. False means it was
    not kept (the caller then removes the upload); a failure here never fails the job.
    """
    from utils import uploads
    try:
        folder = Path(upload).parent
        if path.suffix.lower() == '.docx':
            kept = path
        else:                                    # a legacy .doc: keep what it was converted to
            kept = path.parent / 'kept.docx'
            kept.write_bytes(docx_bytes)
            path.unlink()
        relative = (folder / kept.name).as_posix()
        previous = svc.files.save(document_name, relative)
        if previous and previous != relative:
            uploads.delete_upload(previous, svc.uploads_dir)
        return True
    except Exception:  # noqa: BLE001 - the document is stored; only the download is lost
        logger.warning("Could not keep the Word file of %s", document_name, exc_info=True)
        return False


@app.task(queue=QUEUE_EXTRACT, name="process_document", pass_context=True)
def process_document(context, upload: str, document_name: str, mode: str = "match") -> None:
    """
    Read an uploaded file and store its requirements; in ``match`` mode, then
    queue a match job for the stored document.

    ``upload`` is the file's path relative to the uploads directory. The job is
    queued on ``extract``, ``convert`` or ``ocr`` depending on the file type (see
    ``enqueue_process``). The upload is deleted once the job succeeds and kept if
    it fails, so a retry still has the file.
    """
    from utils import ingest, uploads      # worker-only: the extractors import the embedding stack
    from utils.pdf_text import needs_ocr

    job_id = context.job.id
    svc = services
    try:
        path = uploads.resolve_upload(upload, svc.uploads_dir)

        def on_progress(stage: str, done: int, total: int) -> None:
            svc.store.report_progress(job_id, stage, done, total)

        needs_store = mode != ingest.MODE_COMMENTS
        if path.suffix.lower() == '.pdf' and needs_ocr(path):
            # Load the OCR weights while the most memory is free. The embedding model comes in
            # with the vector store just below; loaded the other way round, the 6.2 GB of weights
            # no longer fit on a busy machine and the worker dies without a message.
            svc.processor.load()
        result = ingest.ingest_document(
            path, document_name, mode, svc.processor,
            svc.vectorstore if needs_store else None, progress=on_progress)

        docx_bytes = result.pop('docx_bytes', None)
        abbreviations = result.pop('abbreviations', None)
        if abbreviations:
            try:
                svc.abbreviations.add(abbreviations, document_name)
            except Exception:  # noqa: BLE001 - a glossary must never fail an upload
                logger.warning("Could not file the abbreviations of %s", document_name, exc_info=True)

        if needs_store:
            document = svc.repository.get_document_by_name(document_name)
            result['document']['id'] = document['id'] if document else None
            if mode == ingest.MODE_MATCH and document:
                # A re-run after a crash can queue a second match job; each saves
                # its own result, so the duplicate is wasted work, not wrong data.
                result['match_job_id'] = match_document.defer(document_id=document['id'])

        svc.store.save_result(job_id, result)
        kept = needs_store and docx_bytes is not None and _keep_original(
            svc, upload, path, document_name, docx_bytes)
        if not kept:
            uploads.delete_upload(upload, svc.uploads_dir)
    except Exception as exc:
        svc.store.report_error(job_id, f"{type(exc).__name__}: {exc}")
        raise


@app.task(queue=QUEUE_MATCH, name="match_document", pass_context=True)
def match_document(context, document_id: int) -> None:
    """
    Match every stored requirement of one document and save the report.

    The report is stored under the job's id; read it with ``JobStore.get_result``.
    """
    job_id = context.job.id
    svc = services
    try:
        document = svc.repository.get_document(document_id)
        if document is None:
            raise ValueError(f"No document with id {document_id}")

        rows = svc.repository.get_requirements(document['name'])
        requirements = [{'id': r['id'], 'text': r['requirement'], 'category': r['category'],
                         'priority': r['priority']} for r in rows]

        def on_progress(stage: str, done: int, total: int) -> None:
            svc.store.report_progress(job_id, stage, done, total)

        # The document is already stored, so each requirement already has its vector. Reading
        # them back means matching embeds nothing: the model calls were most of the time.
        vectorstore = svc.vectorstore
        embeddings = (vectorstore.get_embeddings([r['id'] for r in requirements])
                      if hasattr(vectorstore, 'get_embeddings') else None)

        # What reviewers have said about earlier matches. If it cannot be read the match still
        # runs, just without that help: a down feedback table must not stop anyone's work.
        try:
            memory = svc.feedback.load_memory()
        except Exception as exc:
            logger.warning("Reviewer verdicts could not be loaded; matching without them: %s", exc)
            memory = None

        # Whose URS this is, so that customer's earlier documents are looked at first. As with
        # the verdicts, not being able to read it must not stop the match.
        try:
            preference = preference_for(document['name'], svc.profiles.all())
        except Exception as exc:
            logger.warning("Customer and machine types could not be loaded; "
                           "matching without them: %s", exc)
            preference = None

        report = match_requirements(requirements, document['name'],
                                    master_db=svc.master_db, vectorstore=vectorstore,
                                    progress=on_progress, embeddings=embeddings, feedback=memory,
                                    preference=preference)
        add_match_pictures(report.rows, rows, document['id'], svc.repository)
        svc.store.save_result(job_id, {
            'document': {'id': document['id'], 'name': document['name']},
            **report.to_dict(),
        })
    except Exception as exc:
        svc.store.report_error(job_id, f"{type(exc).__name__}: {exc}")
        raise


async def recover_stalled(application: procrastinate.App,
                          seconds_since_heartbeat: float = STALLED_AFTER_SECONDS) -> List[int]:
    """Requeue jobs whose worker stopped sending heartbeats. Returns their ids."""
    stalled = list(await application.job_manager.get_stalled_jobs(
        seconds_since_heartbeat=seconds_since_heartbeat))
    recovered = []
    for job in stalled:
        await application.job_manager.retry_job(
            job, retry_at=datetime.datetime.now(datetime.timezone.utc))
        logger.warning("Requeued stalled job %s (%s)", job.id, job.task_name)
        recovered.append(job.id)
    return recovered


@app.periodic(cron="* * * * *")
@app.task(queue=QUEUE_MAINTENANCE, name="recover_stalled_jobs")
async def recover_stalled_jobs(timestamp: int) -> List[int]:
    return await recover_stalled(app)


# --------------------------------------------------------------------------- #
# Helpers for the API
# --------------------------------------------------------------------------- #
async def enqueue_process(upload: str, document_name: str, extension: str, mode: str) -> int:
    """Queue the processing of a stored upload, on the queue for its file type."""
    return await process_document.configure(queue=queue_for_extension(extension)).defer_async(
        upload=upload, document_name=document_name, mode=mode)


async def enqueue_match(document_id: int) -> int:
    """Queue a match job for a stored document. Returns the job id."""
    return await match_document.defer_async(document_id=document_id)


# procrastinate's statuses, in the vocabulary the API contract uses.
_PUBLIC_STATUS = {
    'todo': 'queued',
    'doing': 'running',
    'succeeded': 'succeeded',
    'failed': 'failed',
    'cancelled': 'cancelled',
    'aborting': 'cancelled',
    'aborted': 'cancelled',
}


def public_status(procrastinate_status: str) -> str:
    return _PUBLIC_STATUS.get(procrastinate_status, procrastinate_status)


# The jobs a person starts. The rest (recovering stalled jobs, and so on) is upkeep.
USER_TASKS = ('process_document', 'match_document')


def job_summary(job: Any, progress: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """One job as the API returns it."""
    progress = progress or {}
    return {
        'id': job.id,
        'queue': job.queue,
        'task': job.task_name,
        'document_id': (job.task_kwargs or {}).get('document_id'),
        'document_name': (job.task_kwargs or {}).get('document_name'),
        'mode': (job.task_kwargs or {}).get('mode'),
        'status': public_status(job.status),
        'stage': progress.get('stage'),
        'done': progress.get('done', 0),
        'total': progress.get('total', 0),
        'error': progress.get('error'),
    }

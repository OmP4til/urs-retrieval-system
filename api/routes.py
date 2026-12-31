"""Endpoints. See docs/API_CONTRACT.md."""

import asyncio
import json
import logging
from typing import List, Optional
from urllib.parse import quote

from fastapi import (APIRouter, File, Form, HTTPException, Path as PathParam, Query, Request,
                     Response, UploadFile, WebSocket, WebSocketDisconnect)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse

from api import schemas
from api.auth import COOKIE, current_user
from utils import docx_responses, jobs, uploads, word_export
from utils.comment_format import extract_clean_comments
from utils.document_profiles import (MAX_CUSTOMER_CHARS, clean_customer, customer_key,
                                     customer_names, name_on_file)
from utils.docx_pictures import KEY_PATTERN
from utils.ingest import MODE_MATCH, MODE_STORE, MODES
from utils.picture_refs import picture_ref
from utils.responses import DEFAULT_HISTORY_LIMIT, MAX_HISTORY_LIMIT

router = APIRouter(prefix="/api")
logger = logging.getLogger(__name__)

# How often the event stream re-reads a job's state.
EVENT_POLL_SECONDS = 1.0

# How often an open live connection checks that its person is still signed in.
SESSION_CHECK_SECONDS = 60.0


def _services(request: Request) -> jobs.Services:
    return request.app.state.services


def _queue(request: Request):
    return request.app.state.queue


# Ids and counts are stored as 64-bit and 32-bit integers. A number past that cannot be any
# row, and handing it to the database is an error there (a 500 here), not an empty answer.
MAX_ID = 2**63 - 1
MAX_OFFSET = 2**31 - 1


async def _get_job(request: Request, job_id: int):
    if not 0 < job_id <= MAX_ID:
        raise HTTPException(status_code=404, detail=f"No job with id {job_id}")
    found = list(await _queue(request).job_manager.list_jobs_async(id=job_id))
    if not found:
        raise HTTPException(status_code=404, detail=f"No job with id {job_id}")
    return found[0]


# --------------------------------------------------------------------------- #
@router.get("/health", response_model=schemas.Health)
async def health(request: Request):
    svc = _services(request)
    requirements_ok = await run_in_threadpool(svc.repository.check_connection)
    jobs_ok = await run_in_threadpool(svc.store.check_connection)
    return {'status': 'ok' if requirements_ok and jobs_ok else 'degraded',
            'requirements_db': requirements_ok, 'jobs_db': jobs_ok}


@router.get("/master-database", response_model=schemas.MasterDatabaseStats)
async def master_database(request: Request):
    """
    Row counts of the master workbook, the authoritative source matching checks first.
    Read from the file directly (and cached until it changes): the matcher's own class
    loads the embedding model, which an API process must not.
    """
    return await run_in_threadpool(_services(request).master_statistics)


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
def _machine_types(chosen: List[str]) -> List[str]:
    """The chosen machine types as config spells them, in its order. 422 for one not on the list."""
    from config import MACHINE_TYPES
    wanted = {value.strip().casefold() for value in chosen if value.strip()}
    known = {value.casefold(): value for value in MACHINE_TYPES}
    unknown = sorted({value.strip() for value in chosen
                      if value.strip() and value.strip().casefold() not in known})
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown machine type: {', '.join(unknown)}")
    return [value for value in MACHINE_TYPES if value.casefold() in wanted]


def _profiles_or_empty(svc: jobs.Services) -> dict:
    """The profiles, or none: a list of documents is still worth showing without them."""
    try:
        return svc.profiles.all()
    except Exception:  # noqa: BLE001
        logger.warning("Customer and machine types could not be read", exc_info=True)
        return {}


@router.get("/profile-options", response_model=schemas.ProfileOptions)
async def profile_options(request: Request):
    """The customers already on file and the machine types to choose from."""
    from config import MACHINE_TYPES
    profiles = await run_in_threadpool(_profiles_or_empty, _services(request))
    return {'customers': customer_names(profiles), 'machine_types': list(MACHINE_TYPES)}


@router.get("/documents", response_model=List[schemas.Document])
async def list_documents(request: Request):
    svc = _services(request)
    documents = await run_in_threadpool(svc.repository.list_documents)
    profiles = await run_in_threadpool(_profiles_or_empty, svc)
    return [{**document, **profiles.get(document['name'], {})} for document in documents]


@router.put("/documents/{document_id}/profile", response_model=schemas.DocumentProfile)
async def save_profile(request: Request, document_id: int, body: schemas.ProfileBody):
    """
    Say who a stored document is from and what machines it is about. An empty customer leaves
    the one on file; the machine types are replaced by those sent.
    """
    machines = _machine_types(body.machine_types)
    document = await _require_document(request, document_id)
    return await run_in_threadpool(
        _services(request).profiles.save, document['name'], body.customer, machines)


@router.get("/documents/{document_id}/requirements", response_model=List[schemas.Requirement])
async def document_requirements(request: Request, document_id: int,
                                only_commented: bool = False,
                                limit: int = Query(100, ge=1, le=1000),
                                offset: int = Query(0, ge=0, le=MAX_OFFSET)):
    document = await _require_document(request, document_id)
    rows = await run_in_threadpool(_services(request).repository.get_requirements,
                                   document['name'], only_commented, limit, offset)
    return [{
        'id': r['id'],
        'text': r['requirement'],
        'category': r['category'],
        'priority': r['priority'],
        'comments': [{**comment, 'picture': picture_ref(document['id'], comment)}
                     for comment in extract_clean_comments(r['comments'])],
        'picture': picture_ref(document['id'], r),
    } for r in rows]


@router.get("/documents/{document_id}/pictures/{key}")
async def document_picture(request: Request, document_id: int,
                           key: str = PathParam(pattern=KEY_PATTERN)):
    """A picture from the document's Word file, always as a PNG drawn afresh."""
    document = await _require_document(request, document_id)
    try:
        content = await run_in_threadpool(word_export.picture, _services(request), document, key)
    except word_export.FileNotKept as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if content is None:
        raise HTTPException(status_code=404, detail="The document's Word file has no such picture.")
    return Response(content=content, media_type="image/png", headers={'Cache-Control': 'no-store'})


@router.post("/documents/customer", response_model=schemas.CustomerSuggestion)
async def suggest_customer(request: Request, file: UploadFile = File(...)):
    """
    The customer a Word file names ("Customer name: ..."), to fill in the upload form for a person
    to confirm. Nothing is stored. Null when the file does not say, or is not a .docx.
    """
    from utils.deviation_list import find_customer
    found = await run_in_threadpool(find_customer, file.file)
    if not found:
        return {'customer': None}
    profiles = await run_in_threadpool(_profiles_or_empty, _services(request))
    return {'customer': name_on_file(found, customer_names(profiles))}


async def _refuse_another_customers_name(svc: jobs.Services, name: str,
                                         customer: Optional[str]) -> None:
    """
    A document is known by its file name, so a second customer's "URS.docx" would be taken for the
    first one's: the stored file would be matched, and handed to the wrong customer.
    """
    profiles = await run_in_threadpool(_profiles_or_empty, svc)
    on_file = profiles.get(name, {}).get('customer')
    given = clean_customer(customer)
    if on_file and given and customer_key(on_file) != customer_key(given):
        raise HTTPException(status_code=409, detail=(
            f"'{name}' is already stored for {on_file}. If this is a different document, rename the "
            f"file and upload it again. If it is the same one and the customer is wrong, change the "
            f"customer on the Documents page."))


@router.post("/documents", response_model=schemas.UploadAccepted, status_code=202)
async def upload_document(request: Request, response: Response,
                          file: UploadFile = File(...),
                          mode: str = Form(MODE_MATCH),
                          force: bool = Form(False),
                          customer: Optional[str] = Form(None, max_length=MAX_CUSTOMER_CHARS),
                          machine_types: Optional[List[str]] = Form(None)):
    """
    Upload a document to read, store and (by default) match.

    ``mode`` is ``match`` (store, then match), ``store`` (store only) or
    ``comments`` (read the reviewers' comments, store nothing). Returns at once
    with a job to follow; the file is read by a worker.

    ``customer`` and ``machine_types`` say whose URS this is and what it asks for, so matching
    looks at that customer's earlier documents first. They are kept for the two saving modes.

    A file whose name is already stored is not read again unless ``force`` is
    set: ``match`` goes straight to matching the stored
    copy, ``store`` has nothing to do. ``comments`` always reads the file. A name
    stored for a different customer is refused (409).
    """
    if mode not in MODES:
        raise HTTPException(status_code=422, detail=f"mode must be one of {', '.join(MODES)}")

    svc = _services(request)
    try:
        name = uploads.clean_document_name(file.filename)
        extension = uploads.validate_extension(name)
        existing = await run_in_threadpool(svc.repository.get_document_by_name, name)

        # Filed before any job is queued, so the match that follows can read it.
        machines = _machine_types(machine_types or [])
        if existing and mode in (MODE_MATCH, MODE_STORE):
            await _refuse_another_customers_name(svc, name, customer)
        if mode in (MODE_MATCH, MODE_STORE) and (clean_customer(customer) or machines):
            await run_in_threadpool(svc.profiles.save, name, customer, machines or None)

        if existing and not force and mode in (MODE_MATCH, MODE_STORE):
            if mode == MODE_STORE:
                response.status_code = 200
                return {'document_id': existing['id'], 'job_id': None, 'existing': True,
                        'message': f"'{name}' is already stored; nothing to do. "
                                   "Set force to read it again."}
            return {'document_id': existing['id'], 'existing': True,
                    'job_id': await jobs.enqueue_match(existing['id'])}

        from config import MAX_UPLOAD_MB
        stored = await run_in_threadpool(
            uploads.store_upload, file.file, file.filename, svc.uploads_dir,
            MAX_UPLOAD_MB * 1024 * 1024)
    except uploads.UploadRejected as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message)

    try:
        job_id = await jobs.enqueue_process(stored.path, stored.document_name, extension, mode)
    except Exception:
        # No job means nothing would ever read or remove the file.
        await run_in_threadpool(uploads.delete_upload, stored.path, svc.uploads_dir)
        raise
    return {'document_id': existing['id'] if existing else None, 'job_id': job_id,
            'existing': bool(existing)}


# --------------------------------------------------------------------------- #
# Reviewer responses
# --------------------------------------------------------------------------- #
async def _require_document(request: Request, document_id: int) -> dict:
    document = await run_in_threadpool(_services(request).repository.get_document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail=f"No document with id {document_id}")
    return document


async def _require_requirement(request: Request, document: dict, requirement_id: int) -> None:
    """404 unless the requirement is one of this document's own."""
    owner = await run_in_threadpool(
        _services(request).repository.get_requirement_document, requirement_id)
    if owner != document['name']:
        raise HTTPException(
            status_code=404,
            detail=f"Requirement {requirement_id} is not part of document {document['id']}")


@router.get("/documents/{document_id}/responses", response_model=List[schemas.ReviewerResponse])
async def list_responses(request: Request, document_id: int):
    """Every response saved against this document's requirements."""
    await _require_document(request, document_id)
    return await run_in_threadpool(_services(request).responses.list_for_document, document_id)


@router.get("/documents/{document_id}/responses/{requirement_id}/history",
            response_model=List[schemas.ResponseVersion])
async def response_history(request: Request, document_id: int, requirement_id: int,
                           limit: int = Query(DEFAULT_HISTORY_LIMIT, ge=1, le=MAX_HISTORY_LIMIT)):
    """
    Every saved version of one response, newest first.

    The history is append-only, so an answer that was overwritten can always be read
    here. To bring one back, save its text again: that makes a new version on top.
    """
    svc = _services(request)
    document = await _require_document(request, document_id)
    await _require_requirement(request, document, requirement_id)
    return await run_in_threadpool(svc.responses.history, requirement_id, limit)


@router.put("/documents/{document_id}/responses/{requirement_id}",
            response_model=schemas.ReviewerResponse,
            responses={409: {"description": "Someone saved a newer version first. "
                                            "The body carries it in `current`."}})
async def save_response(request: Request, document_id: int, requirement_id: int,
                        body: schemas.ResponseBody):
    """
    Save the reviewer's response to one requirement.

    ``based_on_version`` is the version the reviewer was looking at (0 if none was saved).
    If someone has saved since, nothing is written and the answer is a 409 whose
    ``current`` is what is stored now, so the caller can show it and let the reviewer decide.
    """
    svc = _services(request)
    document = await _require_document(request, document_id)

    await _require_requirement(request, document, requirement_id)

    saved, response = await run_in_threadpool(
        svc.responses.save, document_id, requirement_id, body.text,
        current_user(request).name, body.based_on_version)
    if not saved:
        gone = response['version'] == 0
        return JSONResponse(status_code=409, content={
            'detail': ("This response no longer exists." if gone else
                       f"{response['author'] or 'Someone'} saved a newer version first."),
            'current': response,
        })
    return response


# --------------------------------------------------------------------------- #
# The customer's Word file, with the responses written into it
# --------------------------------------------------------------------------- #
DOCX_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_STYLE = Query(docx_responses.STYLE_AUTO, pattern=f"^({'|'.join(docx_responses.STYLES)})$")


@router.get("/documents/{document_id}/word-export", response_model=schemas.WordExport)
async def word_export_preview(request: Request, document_id: int, style: str = _STYLE):
    """What downloading the document with its responses written in would do, without doing it."""
    document = await _require_document(request, document_id)
    try:
        summary = await run_in_threadpool(
            word_export.preview, _services(request), document, style)
    except word_export.FileNotKept as exc:
        return {'available': False, 'message': str(exc)}
    return {'available': True, **summary}


@router.get("/documents/{document_id}/word-export/file")
async def word_export_file(request: Request, document_id: int, style: str = _STYLE):
    """The customer's Word file with the reviewers' responses written into it."""
    document = await _require_document(request, document_id)
    try:
        content = await run_in_threadpool(word_export.build, _services(request), document, style)
    except word_export.FileNotKept as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    stem = document['name'].rsplit('.', 1)[0]
    name = f"{stem} - with responses.docx"
    ascii_name = ''.join(ch if ' ' <= ch < '\x7f' and ch not in '"\\' else '_' for ch in name)
    return Response(content=content, media_type=DOCX_TYPE, headers={
        'Content-Disposition': f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}",
        'Cache-Control': 'no-store'})


def _as_feedback_verdict(row: dict) -> dict:
    return {'requirement_id': row['requirement_id'], 'matched_requirement': row['matched_text'],
            'verdict': row['verdict'], 'layer': row['layer'], 'author': row['author'],
            'created_at': row.get('created_at')}


@router.get("/documents/{document_id}/feedback", response_model=List[schemas.FeedbackVerdict])
async def list_feedback(request: Request, document_id: int):
    """
    The reviewers' current verdicts on this document's matches: correct or incorrect, newest
    word on each requirement/match pair. A withdrawn verdict is not listed.
    """
    await _require_document(request, document_id)
    rows = await run_in_threadpool(_services(request).feedback.current_for_document, document_id)
    return [_as_feedback_verdict(row) for row in rows if row['verdict'] != 'cleared']


@router.put("/documents/{document_id}/feedback", response_model=List[schemas.FeedbackVerdict])
async def save_feedback(request: Request, document_id: int, body: schemas.FeedbackBody):
    """
    Record verdicts on matches: "this match is correct", "this match is wrong", or withdraw
    one (``cleared``). Appended, never edited, so the record is complete.

    Verdicts take effect the next time the document is matched (queue one with
    ``POST /documents/{id}/match``): confirmed matches are used as confirmed, wrong ones are
    not offered again, and near-identical requirements in any document follow suit.
    """
    from utils.feedback import prepare_item
    svc = _services(request)
    document = await _require_document(request, document_id)

    ids = sorted({item.requirement_id for item in body.items})
    stored = await run_in_threadpool(svc.repository.get_requirement_texts_and_vectors, ids)
    foreign = [i for i in ids if i not in stored or stored[i]['document_name'] != document['name']]
    if foreign:
        raise HTTPException(
            status_code=404,
            detail=f"Requirements {foreign} are not part of document {document['id']}")

    rows = [prepare_item(item.model_dump(), stored[item.requirement_id]['text'],
                         stored[item.requirement_id]['vector'], document['id'], document['name'],
                         current_user(request).name)
            for item in body.items]
    await run_in_threadpool(svc.feedback.record, rows)
    return [_as_feedback_verdict(row) for row in rows if row['verdict'] != 'cleared']


@router.get("/feedback/summary", response_model=schemas.FeedbackSummary)
async def feedback_summary(request: Request):
    """How much reviewers have taught the system, and the accept threshold now in use."""
    from config import HISTORICAL_MATCH_THRESHOLD
    # Counts and the threshold need no vectors, which are most of what a verdict weighs.
    memory = await run_in_threadpool(
        lambda: _services(request).feedback.load_memory(include_vectors=False))
    return memory.summary(HISTORICAL_MATCH_THRESHOLD)


@router.websocket("/documents/{document_id}/live")
async def live_responses(websocket: WebSocket, document_id: int):
    """
    Pushes ``{"type": "response_saved", "document_id", "response"}`` whenever anyone saves a
    response on this document, and ``{"type": "resync"}`` when events may have been missed
    (the client should refetch). Nothing is expected from the client.
    """
    svc = websocket.app.state.services
    document = await run_in_threadpool(svc.repository.get_document, document_id)
    if document is None:
        await websocket.close(code=4404)          # refused before the handshake completes
        return

    await websocket.accept()
    hub = websocket.app.state.hub
    subscription = hub.subscribe(document_id)

    async def drain() -> None:
        """Read (and ignore) whatever the client sends, so a disconnect is noticed."""
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            return

    async def signed_out() -> None:
        """Return once the session has ended: signed out, expired, or the account switched off."""
        token = websocket.cookies.get(COOKIE)
        while await run_in_threadpool(svc.accounts.user_for, token):
            await asyncio.sleep(SESSION_CHECK_SECONDS)

    reader = asyncio.create_task(drain())
    session = asyncio.create_task(signed_out())
    try:
        while True:
            getter = asyncio.create_task(subscription.queue.get())
            await asyncio.wait({getter, reader, session}, return_when=asyncio.FIRST_COMPLETED)
            if reader.done():
                getter.cancel()
                break
            if session.done():
                getter.cancel()
                await websocket.close(code=1008)
                break
            if subscription.overflowed:
                await websocket.close(code=1013)  # too far behind: reconnect and refetch
                break
            await websocket.send_json(getter.result())
    except (WebSocketDisconnect, RuntimeError):
        pass                                       # the client went away mid-send
    finally:
        reader.cancel()
        session.cancel()
        hub.unsubscribe(subscription)


@router.post("/documents/{document_id}/match", response_model=schemas.JobCreated, status_code=202)
async def match_document(request: Request, document_id: int):
    """Queue a match of a stored document. Returns at once; follow the job."""
    await _require_document(request, document_id)
    return {'job_id': await jobs.enqueue_match(document_id)}


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
@router.get("/jobs", response_model=List[schemas.JobListItem])
async def list_jobs(request: Request, limit: int = Query(50, ge=1, le=200)):
    """What has been uploaded and matched, newest first: the way back to an earlier result."""
    manager = _queue(request).job_manager
    found = []
    for task_name in jobs.USER_TASKS:
        found.extend(await manager.list_jobs_async(task=task_name))
    found.sort(key=lambda job: job.id, reverse=True)
    found = found[:limit]

    store = _services(request).store

    def read_state():
        times = store.get_queued_times([job.id for job in found])
        progress = store.get_progress_for([job.id for job in found])
        return [{**jobs.job_summary(job, progress.get(job.id)), 'created_at': times.get(job.id)}
                for job in found]

    return await run_in_threadpool(read_state)


@router.get("/jobs/{job_id}", response_model=schemas.Job)
async def get_job(request: Request, job_id: int):
    job = await _get_job(request, job_id)
    progress = await run_in_threadpool(_services(request).store.get_progress, job_id)
    return jobs.job_summary(job, progress)


@router.get("/jobs/{job_id}/result", response_model=schemas.JobResult)
async def get_job_result(request: Request, job_id: int):
    job = await _get_job(request, job_id)
    result = await run_in_threadpool(_services(request).store.get_result_json, job_id)
    if result is None:
        status = jobs.public_status(job.status)
        if status in ('queued', 'running'):
            raise HTTPException(status_code=409, detail=f"Job {job_id} is {status}")
        raise HTTPException(status_code=404, detail=f"Job {job_id} has no result ({status})")
    return Response(content=result, media_type="application/json")


@router.get("/jobs/{job_id}/events")
async def job_events(request: Request, job_id: int):
    """
    Server-sent events for one job: a ``progress`` event whenever its state
    changes, then a final ``done`` or ``failed`` event and the stream closes.
    """
    await _get_job(request, job_id)            # 404 before the stream starts
    store = _services(request).store

    async def stream():
        last = None
        while True:
            job = await _get_job(request, job_id)
            progress = await run_in_threadpool(store.get_progress, job_id)
            summary = jobs.job_summary(job, progress)

            if summary != last:
                yield f"event: progress\ndata: {json.dumps(summary)}\n\n"
                last = summary
            if summary['status'] in ('succeeded', 'failed', 'cancelled'):
                final = 'done' if summary['status'] == 'succeeded' else 'failed'
                yield f"event: {final}\ndata: {json.dumps(summary)}\n\n"
                return
            if await request.is_disconnected():
                return
            await asyncio.sleep(EVENT_POLL_SECONDS)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

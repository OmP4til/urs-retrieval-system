# URS Response - API contract (draft)

The contract between the React frontend and the Python backend. It is the
target for phases 2 and 3 of the move off Streamlit, written down now so the
shapes are agreed before either side is built.

**Status legend:** *built* means the endpoint is implemented in `api/` and tested,
including against the real databases; *exists* means the shape is implemented
in `utils/`; *new* means it still needs building.

Run it with `python run_api.py` and `python run_worker.py match` /
`python run_worker.py maintenance` (see the README). Ids are integers.

## Principles

- The API is thin. All matching, parsing and comment logic stays in `utils/`;
  an endpoint calls it and returns JSON.
- **Anything slow is a job.** Parsing, OCR, embedding and matching can take
  minutes, so they never run inside a request. A request creates a job and
  returns at once; the browser follows the job and survives a refresh.
- **Documents are identified by id, never by filename.** Two users uploading a
  file with the same name must not collide, and `LIKE %name%` lookups go away.
- No endpoint deletes the whole library. Destructive actions are per document
  and need an admin role.

## Resources

### Signing in

Every `/api` request except the ones marked *open* needs the session cookie that signing in sets
(`urs_session`: HttpOnly, SameSite=Lax, Secure over HTTPS). Without it the answer is `401`, before
the body is read; a WebSocket is refused. The rule is applied to every path at once in `api/auth.py`,
so a new endpoint is protected without doing anything.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/auth/session` | `{user: {email, name} \| null, email_domain}`. *open*, *built* |
| `POST` | `/api/auth/register` | `{name, email, password}`. Creates an account and signs in: `201`. `400` if the address is not at `email_domain` or the password is weak, `409` if the address or the name is taken. *open*, *built* |
| `POST` | `/api/auth/login` | `{email, password}`. `401` if either is wrong (it does not say which), `403` if the account is switched off, `429` after 10 tries in 15 minutes. *open*, *built* |
| `POST` | `/api/auth/logout` | Ends the session. `204`. *open*, *built* |
| `POST` | `/api/auth/password` | `{current_password, new_password}`. `204`, and every other session of that person ends. *built* |

A request body has a size limit, checked from its `Content-Length` before it is read: 64 KB under
`/api/auth/`, `MAX_UPLOAD_MB` for an upload, 32 MB for the rest (`413`, or `411` if the size is missing).

### Documents

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/documents` | Upload a file (multipart: `file`, `mode`, `force`, `customer`, `machine_types`). Returns `202 {document_id, job_id, existing}`; see *Uploading* below. *built* |
| `GET` | `/api/documents` | List stored documents with requirement counts, `customer` and `machine_types`. *built* |
| `GET` | `/api/profile-options` | `{customers, machine_types}`: names already on file, and the list in `config.MACHINE_TYPES`. *built* |
| `PUT` | `/api/documents/{id}/profile` | `{customer, machine_types}` for a stored document. An empty customer keeps the one on file; the machine types are replaced. `422` for a type not on the list. *built* |
| `GET` | `/api/documents/{id}/requirements` | Requirements with their parsed comments. Query: `only_commented`, `limit` (1-1000, default 100), `offset`. 404 for an unknown document. *built* |
| `POST` | `/api/documents/{id}/match` | Queue a match of an already-stored document. Returns `202 {job_id}`. *built* |
| `DELETE` | `/api/documents/{id}` | Remove one document. Left out of v1 (accounts have no admin role to restrict it to). *new* |

### Uploading

`POST /api/documents` takes a multipart form: `file`, `mode` and `force`, and optionally `customer` and `machine_types`
(repeated). Those two are kept for `match` and `store`, and decide whose earlier documents are
looked at first: a good match (`CUSTOMER_MATCH_THRESHOLD`, 0.70) from the same customer is used
ahead of better scores elsewhere, and ahead of the master database too if it has a comment.

| `mode` | What the job does |
|---|---|
| `match` (default) | Reads the file, stores its requirements, then queues a match job. |
| `store` | Reads the file and stores its requirements. |
| `comments` | Reads the reviewers' comments and stores nothing; the result lists them. |

The request returns at once with a job to follow, and a worker reads the file.
A `.docx` goes to the `extract` queue, a `.doc` to `convert` and a PDF to `ocr`,
so a slow scanned PDF never holds up a Word document.

```json
{ "document_id": null, "job_id": 15, "existing": false, "message": null }
```

- **`document_id` is `null` for a new file.** A document's id comes from its
  stored rows, so it exists only once the job has saved them. Read it from the
  job's result.
- **A file whose name is already stored is not read again** unless `force` is
  set, as in the Streamlit app. `match` goes straight to matching the stored
  copy (the job is a match job); `store` returns `200` with `job_id: null`.
  `comments` always reads the file. `force` reads it again.
- **Saving is safe to repeat.** Re-reading a stored document skips the
  requirements already saved (`added: 0, skipped: 331`), so `force` and a crash
  recovery never duplicate rows.

Refused before anything is queued, with nothing saved:

| Status | When |
|---|---|
| `400` | no usable file name, or an empty file |
| `413` | larger than `MAX_UPLOAD_MB` (default 200 MB), cut off while streaming |
| `415` | not `.docx`, `.doc` or `.pdf` (Excel gets its own message: this branch cannot read it), or the content does not look like its extension |
| `422` | unknown `mode`, or no file |

Accepted files are saved as `uploads/<random id>/source.<ext>`; the name the user
gave is kept only as the document's name, never as a path. The file is deleted
when the job succeeds and kept when it fails, so a retry still has it.

Result of a saving job (`GET /api/jobs/{id}/result`):

```json
{
  "mode": "match",
  "document": { "id": 6032, "name": "GLATT copy.docx" },
  "extracted": 331, "added": 331, "skipped": 0,
  "with_comments": 90, "total_comments": 97,
  "by_category": { "control": 142, "safety": 26, "...": 0 },
  "by_priority": { "critical": 159, "medium": 90, "...": 0 },
  "match_job_id": 17
}
```

`match_job_id` is present in `match` mode: follow that job for the three tables.
`updated` counts the already stored requirements whose comments or pictures changed on this reading.
`unplaced_comments` lists the Word comments that could not be placed on one requirement, as
`{on, comment}`: the line each is on and what it says.
In `comments` mode the result is `{mode, document, commented_requirements,
total_comments, authors}`.

Verified on the real data: a copy of the GLATT sample uploaded under a new name
was read with Docling (331 requirements, 97 comments paired - the figures
`HOW_IT_WORKS.md` records), stored, and matched: 9 in the master database, 322
in the history (all at similarity 0.98 or above), none unmatched.

**Document ids (interim).** The requirements table has no documents table, so a
document's id is the smallest `requirements.id` among its rows - the same `id`
`get_all_documents` already reports. Documents are looked up by exact name, never
`LIKE`. A real documents table would change the id, so it is deferred until the
shared schema can be changed deliberately.

### Health

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/master-database` | Row counts of the master workbook: `{available, total_requirements, requirements_with_responses, requirements_without_responses, unique_deviation_ids}`. Read from the file by `utils/master_workbook.py` (no model), cached until the file changes. A missing or unreadable workbook is `200` with `available: false` and zero counts. *built* |
| `GET` | `/api/health` | `{status: "ok" \| "degraded", requirements_db, jobs_db}`. *built* |

### Jobs

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/jobs?limit=50` | Recent uploads and matches, newest first (`limit` 1-200). Each is a job as below plus `created_at`, when it was queued. Upkeep jobs are left out. It is how a person finds an earlier result again. *built* |
| `GET` | `/api/jobs/{id}` | Current state. *built* |
| `GET` | `/api/jobs/{id}/result` | The finished job's result (for a match job, the report below). `409` while queued or running, `404` if it failed or does not exist. *built* |
| `GET` | `/api/jobs/{id}/events` | Server-sent events: a `progress` event whenever the state changes, then `done` or `failed`, then the stream closes. *built* |

```json
{
  "id": 8,
  "queue": "match",
  "task": "match_document",
  "document_id": 5113,
  "status": "running",
  "stage": "historical",
  "done": 112,
  "total": 331,
  "error": null
}
```

`status`: `queued` | `running` | `succeeded` | `failed` | `cancelled`.
`stage`: `parsing` | `structuring` | `comments` | `storing` (upload jobs),
`master` | `historical` (match jobs), or `failed` when `error` is set. Upload jobs
also report `document_name` and `mode`; match jobs report `document_id`.

`stage`, `done` and `total` are the values `match_requirements` reports through
its `progress(stage, done, total)` callback. `error` is `"ExceptionType: message"`
for a failed job. Progress is written at most twice a second, always including
the final step, so a stream may skip intermediate counts.

### Matches

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/jobs/{id}/result` | The three result tables of a match job. *built* (above) |
| `GET` | `/api/documents/{id}/matches` | The latest result for a document, without knowing the job id. *new* |
| `GET` | `/api/documents/{id}/matches/export?table=deviation\|historical\|no_match\|all` | CSV download. *new* |

The result body is `MatchReport.to_dict()` plus the document it was run for.
Verified on the real data: the 331-requirement GLATT document returns
`total 331, deviation 9, historical 142, no_match 180` through the API, the same
as the Streamlit app, including after a worker crash and recovery.

```json
{
  "document": { "id": 5113, "name": "URS Coating Machine Rev 1 - GLATT comments 03092025.docx" },
  "counts": { "total": 331, "deviation": 9, "historical": 142, "no_match": 180 },
  "deviation":  [ MatchRow, ... ],
  "historical": [ MatchRow, ... ],
  "no_match":   [ MatchRow, ... ]
}
```

`MatchRow` (`utils/matching_service.py`) *exists*:

| Field | Type | Meaning |
|---|---|---|
| `requirement` | string | The URS requirement text |
| `requirement_id` | number \| null | The stored requirement's row id, which a response is saved against. Null only for requirements that did not come from the database |
| `category`, `priority` | string | From extraction; `"Unknown"` if absent |
| `layer` | `"master"` \| `"historical"` \| `"none"` | Which source produced the candidate |
| `accepted` | bool | Whether it cleared the threshold. A `historical` row with `accepted: false` sits in `no_match` |
| `matched_requirement` | string | The candidate's text |
| `match_source` | string | `"Master DB (DEV-12)"`, or the source document's name |
| `match_customer` | string \| null | Whose document a historical match came from, when known |
| `same_customer`, `same_machine` | bool | It is this document's customer, or shares a machine type |
| `comments` | string | The master response, or the matched row's comments |
| `similarity` | number 0-1 | Calibrated score |
| `match_type` | string | `exact`, `semantic`, ... |
| `deviation_id` | string \| null | Master database id |
| `error` | string \| null | Set when matching this requirement failed |

Each requirement appears in exactly one table, so the three counts always sum
to `total`. A row with an `error` is listed under `no_match`, never dropped.

### Responses (what reviewers write)

Streamlit never saved these - edits lived only in the browser and the CSV. They are
now saved on the server, which is what lets several people work on one document.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/documents/{id}/responses` | Every response saved against the document's requirements. *built* |
| `PUT` | `/api/documents/{id}/responses/{requirement_id}` | Save one. Body: `{text, based_on_version}`. *built* |
| `GET` | `/api/documents/{id}/responses/{requirement_id}/history` | Every saved version, newest first. Query: `limit` (1-200, default 50). 404 as for `PUT`. *built* |

A response belongs to a **stored requirement**, not to one match run, so it shows on
the same requirement in every later match of the document. Each has a `version`,
which starts at 1 and goes up with every save, plus the `author` and `updated_at`:

```json
{ "requirement_id": 6015, "document_id": 5953, "text": "...", "author": "Asha",
  "version": 3, "updated_at": "2026-12-10T11:02:56+05:30" }
```

**Concurrent editing.** `based_on_version` is the version the reviewer was looking
at (0 if nothing was saved). The save is one conditional SQL statement, so it
succeeds only if that is still the stored version; otherwise nothing is written and
the answer is `409` with what is stored now, for the client to show:

```json
{ "detail": "Asha saved a newer version first.", "current": { "...": "the stored response" } }
```

Two saves racing for the same version cannot both win (verified with 16 simultaneous
connections). The React app shows both versions and lets the reviewer keep theirs or
take the other.

| Status | When |
|---|---|
| `200` | Saved; the body is the response, at its new version |
| `404` | Unknown document, or a requirement that is not part of it |
| `409` | A newer version exists (or the response being updated no longer exists) |
| `422` | `text` over 20,000 characters, or a missing/negative version |

`text` may be empty: clearing a response is a save, distinct from never having
written one. `author` is the name on the account that saved it, whatever the request says.
Responses from before there were accounts keep the name that was typed, or none.

Responses live in the job queue database (`urs_jobs.requirement_responses`), never
in the shared requirements database.

**History.** Every successful save also appends a row to
`requirement_response_history`, in the same transaction, so a version is in the
history exactly when it was saved. A refused save writes nothing, and nothing ever
edits or deletes a history row, so an answer that was overwritten can always be read
back:

```json
[ { "requirement_id": 6015, "version": 3, "text": "Ben: no NDA is needed.", "author": "Ben", "saved_at": "..." },
  { "requirement_id": 6015, "version": 2, "text": "Asha: NDA wording agreed.", "author": "Asha", "saved_at": "..." } ]
```

There is no "restore" endpoint: restoring is saving the old text again, with
`based_on_version` set to the current version. That adds a new version on top, so the
usual version rule applies, the history stays a faithful record, and a restore can
itself be undone. Responses saved before history existed have only their current
version on record (added by the migration, once).

Verified against real PostgreSQL: when the history insert is forced to fail, the save
does not happen and nothing is announced; 16 racing saves produce one winner and
exactly one extra history row. In the browser, an answer Ben overwrote was restored
by Asha from the history, and Ben's page showed the restore without a reload.

### Verdicts (what reviewers tell the system about a match)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/documents/{id}/feedback` | The current verdicts on the document's matches: `[{requirement_id, matched_requirement, verdict, layer, author, created_at}]`. `verdict` is `correct` or `incorrect`; a withdrawn one is not listed. *built* |
| `PUT` | `/api/documents/{id}/feedback` | Record verdicts. Body: `{items: [{requirement_id, verdict, layer, matched_requirement, match_source?, deviation_id?, comments?, similarity?}]}`, 1-500 items. `verdict` is `correct`, `incorrect` or `cleared` (withdraw). All or nothing: a requirement that is not part of the document is a `404` and nothing is saved. Returns the verdicts as now recorded. *built* |
| `GET` | `/api/feedback/summary` | `{total, correct, incorrect, base_threshold, threshold_in_use, learned_threshold}`. `learned_threshold` is null until there is enough evidence (see below). *built* |

Verdicts live in the job queue database (`urs_jobs.match_feedback`), append-only: changing your
mind adds a row and the newest row for a (requirement, match) pair is its current verdict. They are
keyed by the *wording* of the requirement and the match, not by row ids, so they apply wherever the
same requirement and match turn up, in any document. A row also keeps the requirement's embedding
(read from the requirements table, never computed by the API) so near-identical requirements can be
recognised.

Nothing changes until the document is matched again (`POST /api/documents/{id}/match`). The match
job then:

* uses a **confirmed** match as confirmed, whatever its score (`feedback: "confirmed"` on the row);
* never offers an **incorrect** match again for that requirement - the next best is used, or the
  requirement goes to No Match;
* lets a requirement whose calibrated similarity to a judged one is at least
  `FEEDBACK_INHERIT_SIMILARITY` (0.90) inherit its verdict (`feedback: "learned"`);
* sets the historical accept threshold from the verdicts once there are `FEEDBACK_MIN_LABELS`
  of them (see `FeedbackMemory.learned_threshold`).

A match result carries a `learning` object saying what the verdicts changed in that run.

### The customer's Word file with the responses in it

A stored `.docx` (or a `.doc`, as converted) is kept after it is read, so the responses reviewers
saved can be written back into the customer's own file. A document read before this existed has no
kept file and says so.

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/documents/{id}/pictures/{key}` | A picture of the document's Word file, as a PNG. The keys are in `picture: {document_id, keys, read}` on requirements and comments, and in `requirement_picture`, `matched_picture` and `comment_picture` on match rows; `read` means the text was read from the picture and has to be checked. `404` when the file has no such picture or was not kept. *built* |
| `GET` | `/api/documents/{id}/word-export?style=auto\|comments` | What a download would do, without doing it: `{available, message, responses, in_column, columns, as_comments, already_there, unplaced: [{requirement_id, text, reason}]}`. `available` is false (with a `message`) when the original file was not kept. *built* |
| `GET` | `/api/documents/{id}/word-export/file?style=auto\|comments` | The Word file, saved as `<name> - with responses.docx`. `409` when the original was not kept; `422` for an unknown style. *built* |

`auto` writes a response into the supplier's answer column ("Vendor Remarks", "Supplier Response")
of the table the requirement sits in, in the requirement's row, and adds a Word comment on the
requirement's text where the table has no such column or the requirement is outside a table.
`comments` always adds a comment. Responses that cannot be found in the file are listed in
`unplaced` and left out. Nothing is written to the stored file: each download starts from the original.

### Master database statistics

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/master-database` | Row counts of the master workbook (`get_statistics`). *new*. Not built yet: `MasterDatabase` loads the embedding model in its constructor, so the API cannot use it as is. This needs a model-free way to read the workbook's counts. |

### Live updates

| Method | Path | Purpose |
|---|---|---|
| `WS` | `/api/documents/{id}/live` | Pushes a message whenever anyone saves a response on the document. *built* |

```json
{ "type": "response_saved", "document_id": 5953, "response": { "...": "the saved response" } }
{ "type": "resync" }
```

`resync` means events may have been missed (the server's database listener
reconnected), so the client should refetch the list. Nothing is expected from the
client. An unknown document is refused at the handshake (close code 4404), and a
client that falls more than 200 events behind is disconnected (1013) and should
reconnect and refetch.

How it works: a save sends `pg_notify('response_saved')` in the same transaction as the
write, so only committed saves are announced, and the payload is ids and a version (a
notification is limited to 8 kB; a response can be longer). Each API process listens
and pushes the full response to its connected browsers, so a save through any process
reaches every browser, with no Redis. If that listener's connection drops, it
reconnects with backoff and tells every client to resync. The React app reconnects the
same way and shows "Reconnecting" while the socket is down.

Verified against real PostgreSQL and two browser tabs: another reviewer's save appeared
on an open page in about 0.4 s; after stopping and restarting the API, both the page
and the database listener recovered by themselves and the next save arrived.

## Decisions

| Question | Decision | Consequence |
|---|---|---|
| Authentication | **None for now** | No verified identity, so no real "admin" role. `author` is a self-declared display name the browser sends, not proof of who wrote it. Destructive endpoints (`DELETE /api/documents/{id}`) are left out of v1 or sit behind a config flag. The service must only listen on a trusted network. |
| Realtime | **Live updates** | The WebSocket above. Postgres `LISTEN/NOTIFY` fans events out to every API process, so no extra service is needed. |
| Job queue | **Postgres-backed queue** | Jobs live in a table and workers claim them with `SELECT ... FOR UPDATE SKIP LOCKED`. No new service, and it runs natively on Windows. See the queue note below. |
| Scale and host | **Small team, one Windows PC** | Word COM for `.doc` conversion keeps working. One machine, so the OCR and embedding workers share its CPU and RAM. |

### Queue note

- **Why Postgres and not Celery + Redis.** The queue is for a handful of jobs
  that each run for minutes, so throughput is irrelevant. Postgres is already
  running; Redis has no native Windows build and Celery does not officially
  support Windows. A job is created in the same transaction as its document
  row, so neither can exist without the other, and jobs survive a restart.
- **Queues and workers.** One queue per kind of work: `extract` (.docx),
  `convert` (.doc, Word COM is one-at-a-time), `ocr` (PDFs; a single OCR model
  copy, ~7.6 GB of RAM on CPU, minutes per page), `match` and `maintenance`.
  Workers (`run_worker.py <name>`): `ingest` serves `extract` and `convert`,
  `ocr`, `match` and `maintenance`, each running one job at a time. Each worker
  process that stores or matches holds one embedding model (~1.3 GB), shared by
  everything in it (`utils/embedding_model.py`; the match worker used to hold two
  copies, which cost about 1.2 GB and 4 s of start-up). Start only the workers you
  need - `ocr` only if scanned PDFs are expected.
- **Implementation: `procrastinate` 3.x.** Chosen after a spike on this Windows
  PC (Python 3.13, PostgreSQL 16.10). It uses `psycopg` 3 alongside the
  existing `psycopg2`; the two do not interfere. The spike showed:
  - Workers run natively on Windows. A queue's concurrency limit is honoured
    (`ocr` never ran more than 1 job, `match` never more than 2), and queues
    run alongside each other.
  - A job starts about 0.7 s after enqueue (wake-up by notification, not
    polling), and progress sent with `pg_notify` from worker threads reaches a
    listener.
  - A document row and its job can be written in one transaction through the
    `procrastinate_defer_jobs_v2` SQL function: a rollback leaves neither, a
    commit leaves both.
- **Event loop on Windows.** Async `psycopg` refuses Windows' default
  `ProactorEventLoop`. A plain `uvicorn` start hangs at startup because the
  connection pool never connects. The API is therefore started from
  `run_api.py`, which runs uvicorn with `loop="none"` inside
  `asyncio.run(..., loop_factory=asyncio.SelectorEventLoop)`. Verified. The
  `procrastinate worker` command handles this itself.
- **Stuck jobs are not recovered automatically.** A worker records a
  heartbeat. When a worker is killed mid-job, its job stays `doing`
  indefinitely, even with a fresh worker running. `get_stalled_jobs()` finds
  it by heartbeat and `retry_job()` requeues it (verified: the job finished on
  a new worker with `attempts=2`), so a periodic `recover_stalled` task in the
  `maintenance` queue does exactly that every minute.
- **Jobs must be safe to run twice.** A recovered job restarts from the
  beginning. Saving requirements already skips duplicates per document. Long
  OCR jobs should checkpoint per page so a crash does not repeat finished
  pages (later work).
- **No graceful stop on Windows.** procrastinate skips signal handling there,
  so stopping a worker looks like a crash and goes through the recovery path.
- **Progress today.** Workers write `stage`, `done` and `total` to a
  `job_progress` row and `pg_notify` as well. The SSE endpoint polls the row
  once a second for now; switching it to the `LISTEN` side needs no change to
  workers.
- **Progress.** Workers write `stage`, `done` and `total` to the job row and
  `NOTIFY` on the job's channel; the API forwards that to the SSE and
  WebSocket streams.

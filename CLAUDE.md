# Project conventions

Rules for where things live in this repository. Follow them when adding files.

## Where files go

| Location | What belongs there | What does not |
|---|---|---|
| **root** | Entry points you run directly, plus configuration: `config.py`, `requirements*.txt`, `README.md`, `.env.example`, and CLI scripts such as `standalone_holistic_extraction_ocr.py`, `run_api.py`, `run_worker.py` and `manage_users.py` | Anything you would not run or edit as configuration |
| **`api/`** | The HTTP layer only: routes, response schemas, the app factory. Each endpoint validates input, calls into `utils/`, and returns JSON | Business logic, SQL, or model loading — put that in `utils/` |
| **`frontend/`** | The React app (TypeScript, Vite). Everything in it follows the structure and rules in *The frontend* below | Python, or hand-written files in `frontend/dist/` (build output) |
| **`utils/`** | Importable library code. The only package `api/`, the workers and the CLIs import from | Scripts meant to be executed directly |
| **`tests/`** | Automated verification. **All** `test_*.py` files | Manual/one-off tools |
| **`scripts/`** | One-off maintenance and debugging tools, run by hand: DB checks, migrations, diagnostics | Anything the app imports at runtime |
| **`docs/`** | Reference and historical documentation | The branch README, which stays at the root |
| **`data/`** | `master_database.xlsm`, and sample documents under `data/samples/` | Generated output — write that to a temp directory |

## Naming

- **`tests/` uses `test_*.py`.** Nothing outside `tests/` may be named
  `test_*.py`. A future `pytest` run must collect the real tests and nothing
  else — manual scripts named `test_*` would be collected and would fail or,
  worse, write to the database.
- **`scripts/` uses a verb prefix**: `check_*`, `fix_*`, `migrate_*`,
  `clear_*`, `diagnose_*`. Never `test_*`.

## Is it a test or an entry point?

A file that **writes to the database, or is part of the product's normal
operation**, is an entry point — it belongs at the root regardless of its name.
A file that only **reads and asserts** is a test and belongs in `tests/`.

`standalone_holistic_extraction_ocr.py` writes extracted requirements to
Postgres, so it is an entry point despite being run manually.

## Paths

**Never hardcode a path to a data file**, and never build one from the current
working directory. Resolve through `config.py`, which anchors everything to
`PROJECT_ROOT` (derived from `config.py`'s own location):

```python
from config import MASTER_DB_PATH, SAMPLES_DIR, DATA_DIR
```

These are `pathlib.Path` objects and are overridable via the `MASTER_DB_PATH`
and `URS_DATA_DIR` environment variables. This is what lets the app and tests
run from any working directory.

A script that needs the project root on `sys.path` should derive it, not
hardcode it:

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
```

## Secrets

No credentials in the repository — not in code, not in docs, not as a default
value. Read them from the environment and fail with a clear message when
missing, as `get_db_password()` does. `.env` is gitignored; document new keys in
`.env.example` instead.

## Branches

`unlimited-ocr-extraction` and `gemini-preprocessing` are kept independent, with
no shared backend switch. Do not add Gemini code to the OCR branch or vice
versa. They share the `urs_gemini` database schema on purpose, so the two
extraction approaches can be compared on the same documents.

## The API and its workers

The API (`api/`, started by `run_api.py`) and the workers (`run_worker.py`) are
separate processes. They share code through `utils/` and nothing else.

- **The API process never loads a model.** `utils.postgres_vectorstore_gemini`
  and `utils.master_database` load the embedding model, so `api/` must not import
  them, directly or through another module. Light modules
  (`utils.repository`, `utils.job_store`, `utils.db_config`,
  `utils.matching_service`) are the API's data access. Anything slow is a job:
  the endpoint enqueues it and a worker does the work.
- **Everyone signs in, and access is closed by default.** `api/auth.py` refuses every `/api` path,
  WebSockets included, unless it is in `OPEN_PATHS`; do not add to that list. Whose work something is
  comes from `current_user(request)`, never from the request's body. The rules (addresses at
  `LOGIN_EMAIL_DOMAIN`, unique names, scrypt hashes, sessions stored as hashes, the limit on guesses)
  are in `utils/accounts.py`, and accounts are managed with `manage_users.py`.
  `tests/test_accounts.py` walks every route and fails if one answers a stranger.
- **Database connections come from `utils/database.py`.** One small pool per database per process,
  used as `jobs_db.run(work)` or `requirements_db.run(work)`. Never open a connection per request or
  per thread: that used up all 100 of PostgreSQL's with 10 people. Do not call the database again
  from inside `work`; it would wait for a second connection while holding the first.
  `tests/test_database.py` pins what happens when PostgreSQL restarts.
- **One embedding model per process.** Get it with
  `utils.embedding_model.get_embedding_model()`; never construct `SentenceTransformer`
  yourself. Each module that did so held its own 1.3 GB copy (a match worker held
  two). The shared one is loaded once, even when threads ask at the same moment, and
  its `encode` is locked because the fast tokenizers fail if two threads use them at
  once. `tests/test_embedding_model.py` fails if anything else builds a model.
- **Responses go back into the customer's own Word file** (`utils/docx_responses.py`, python-docx and
  lxml only, so the API may call it). The worker keeps the `.docx` it read (`document_files`, jobs
  database) and each download starts from that original; nothing is ever written back to the stored
  file. A response goes into the supplier's answer column when the table has one (a header that says who
  answers, or a lone, still-empty "Remarks"), and becomes a Word comment otherwise. A requirement that
  cannot be found in the file is reported, never guessed. `tests/test_docx_responses.py` pins the rules.
- **Claude is optional and has one door.** Call it only through `utils.claude_client.ClaudeClient`,
  never the SDK directly: it is off unless `URS_CLAUDE_ENABLED=true`, records every request's cost in
  `claude_usage` (jobs database, rows only ever added) and stops at `URS_CLAUDE_MONTHLY_BUDGET_USD`.
  What it sends leaves this computer, so send only what the task needs. A match must still work
  when Claude is off, over budget or unreachable. `tests/test_claude_client.py` pins the rules.
- **Run the app with `run_app.py`.** It starts the API and the workers, restarts any that
  die, and starts the OCR worker only while a PDF is queued (`utils/supervisor.py`; the
  rules are tested in `tests/test_supervisor.py`). Its children are put in a Windows job
  object so they die with it: Task Scheduler ends a task abruptly, and an orphaned worker
  keeps 2 GB. Anything new that must run alongside the API is a program in
  `run_app.build_programs`, not a separate instruction to start it by hand.
- **Load the OCR model before the embedding model.** On a CPU-only machine the 6.2 GB OCR
  weights only just fit; with the embedding model already loaded they do not, and the
  process dies with an access violation and no traceback. `process_document` loads the OCR
  processor first for a PDF, and `UnlimitedOCRProcessor.load` refuses, with a readable
  error, when less than `UNLIMITED_OCR_MIN_FREE_GB` is free. Tests in `tests/test_jobs.py`
  and `tests/test_ocr_processor.py` pin both.
- **A PDF that contains its text never goes to the OCR model.** `utils/pdf_text.py` (PyMuPDF only) reads
  the text, the table rows and the highlighted comments exactly, in seconds and without the 7 GB.
  `needs_ocr` decides, for `process_document` and `read_document` alike: one scanned page, unreadable
  fonts or a file that will not open sends the whole PDF to the OCR model, so nothing is lost silently.
  A comment goes to the words it marks or the row they stand in, never to similar wording.
  `tests/test_pdf_text.py` pins the rules.
- **A Glatt deviation list is read by its columns** (`utils/deviation_list.py`, python-docx and lxml only).
  A Word file that is mostly a table with a filled-in Glatt answer column becomes one requirement per
  row, with that answer as its comment, stored and matched like any other document. Only the wording
  and the answer are read: internal comments and the sales strategy page must never be stored. A list
  that gives only clause numbers, or pictures that cannot be read, is refused with the reason. The customer it names is only suggested
  (`POST /api/documents/customer`); a person confirms it on the upload form. A document is known by its
  file name, so a name stored for another customer is refused (409). `tests/test_deviation_list.py`
  pins the rules.
- **A picture of text in a Word file is read; a drawing is only shown.** `utils/docx_pictures.py` finds the
  pictures (never in page headers, never the part cropped away in Word), `utils/picture_text.py` reads them
  with the text reader in Windows, on this computer, and `utils/document_pictures.py` puts the text where the
  picture stands: in the requirement, or in the comment or answer it is part of. Text read this way is always
  stored with `from_picture` and the pictures' keys, and shown as "Read from a picture, please check" beside
  the original; a sign the reader left out is marked `[?]`, never guessed. Only the key is stored: the picture
  is taken from the kept Word file (`GET /api/documents/{id}/pictures/{key}`) and drawn afresh as a PNG. WMF
  and EMF are not opened. No picture may ever stop an upload. `tests/test_document_pictures.py` pins the rules.
- **A Word comment goes to the requirement it stands on, by place and not by wording**
  (`utils/comment_places.py`, lxml only). The requirements are found again in the file and get the comments
  whose stretch touches them. A commented line that was not a requirement ("Mixer speed | in rpm", a heading)
  becomes one, because somebody answered it. What the place cannot settle, such as a line that stands twice, is
  never guessed: it is returned as `unplaced_comments` and shown after the upload. The older pairing by wording
  in `utils/unlimited_ocr_processor.py` is for PDFs and for a file that cannot be followed.
  Reading a stored file again (`force`) updates the comments on the rows it already has and keeps their ids,
  which the reviewers' responses are filed under. `tests/test_comment_places.py` pins the rules.
- **Never embed what is already stored.** Embedding is nearly all of the time (about 15 texts a
  second on CPU). A stored document's vectors are in the table, so `match_document` reads them
  (`get_embeddings`) and passes them to `match_requirements(embeddings=...)`, which searches the
  library with `search_by_vectors` over one connection. Storing goes through `_embed_texts`: one
  batch, and a text already stored reuses its vector. Do not add a call that encodes one text at a
  time inside a loop. `tests/test_embedding_reuse.py` and `tests/test_matching_service.py` pin this.
- **Reviewers' verdicts are append-only and live in the jobs database.** `match_feedback`
  (`utils/feedback.py`, created by `scripts/migrate_jobs_schema.py`) records Correct/Wrong on a match,
  keyed by the wording of the requirement and the match, never by row id. Never update or delete its
  rows: changing a mind adds a row and the newest wins. The API only writes and lists them; the
  match job builds a `FeedbackMemory` and passes it to `match_requirements(feedback=...)`, which
  uses confirmed matches, drops rejected ones, and lets near-identical requirements inherit both.
  A feedback table that cannot be read must never stop a match (`match_document` falls back to
  matching without it). `tests/test_feedback.py` pins the rules.
- **The OCR model is pinned to one commit** (`UNLIMITED_OCR_REVISION` in `config.py`).
  The model runs with `trust_remote_code`, so its Python files are downloaded and executed;
  following `main` would let an upstream change run new code here unannounced. Both the
  tokenizer and the weights load at that commit. To upgrade: change the hash, run a PDF
  through, check the output, commit the new hash. Never set it to a branch name.
- **The API refuses other websites' requests.** `api/security.py` rejects an unsafe request or a
  WebSocket whose `Origin` is not its `Host`, and adds the security headers. Do not add CORS
  or loosen it to make a cross-origin tool work; run the tool through the API's own address.
  It also refuses any `Host` other than localhost, the machine's name, an IP address or a name in
  `URS_ALLOWED_HOSTS`, so another domain pointed at this computer cannot read anything.
  `tests/test_api.py` pins it.
- **Start the API with `run_api.py`, never a bare `uvicorn`.** On Windows the
  default event loop cannot drive async psycopg, and a plain `uvicorn` hangs at
  startup. The same applies to workers: use `run_worker.py`.
- **Jobs must be safe to run twice.** A crashed worker's job is requeued by the
  maintenance worker and restarts from the beginning. Write results with an
  upsert, never a bare insert.
- **Everything the API owns lives in its own database** (`JOBS_DB`, default `urs_jobs`):
  the job queue, job progress and results, reviewers' responses and their history.
  Created by `scripts/migrate_jobs_schema.py`. The response history is append-only:
  never update or delete its rows. Never add tables to the shared
  requirements database from the API.

## The frontend

`frontend/` is a React 19 + TypeScript app built with Vite. Run `npm run check` in
that folder before committing: it runs the typecheck, ESLint, Prettier and the
tests, and all four must pass. The API serves the build (`npm run build`), so one
process answers the pages and `/api`.

**Structure.** Code is grouped by what it is for, then by feature:

```
frontend/src/
  app/          wiring only: providers, router, the not-found page
  api/          the ONLY code that talks to the server: types, client, one file per resource
  features/     one folder per screen area: upload, jobs, matches, documents, activity, auth
    <feature>/    its pages, components, hooks and helpers, plus an index.ts (its public face)
  components/   shared building blocks
    ui/           buttons, cards, progress bars: no knowledge of the app's data
    layout/       the app shell, header, navigation
  hooks/        hooks used by more than one feature
  lib/          pure functions (csv, formatting, storage): no React, no DOM unless it says so
  styles/       design tokens and base styles
  test/         test setup, fixtures, fakes
```

**Rules.** Those marked *(lint)* fail `npm run check`; the rest are conventions that
review has to catch, so follow them anyway.

- **Only `src/api/` calls `fetch`** *(lint)*. Components and hooks call the functions it exports,
  so URLs, errors and parsing live in one place.
- **Features are independent** *(lint)*. A feature may import another only through its
  `index.ts`, never its internals. Shared things go in `components/`, `hooks/`, `lib/`
  or `api/`.
- **The Rules of Hooks and effect dependencies** *(lint)* are errors, as is state set
  synchronously inside an effect. Derive values during render instead of storing them;
  use effects only to synchronise with something outside React (the event stream, the
  document title).
- **No `any`, no non-null `!`, no floating promises**, and exhaustive `switch`es on
  unions *(lint)*. Type the server's shapes in `api/types.ts`, mirroring `api/schemas.py`.
- **Accessibility** *(lint, in part: `jsx-a11y` checks labels, alt text and roles)*. Beyond
  that, by hand: a scrolling region is focusable and named, status changes are announced, and colour
  is never the only signal.
- **One component per file**, named export, props typed. A component with logic
  worth testing keeps the logic in a hook or a `lib/` function.
- **Styles are CSS Modules** next to the component, using the tokens in
  `styles/tokens.css`. No inline colours or magic numbers.
- **Tests sit next to what they test** (`X.test.ts(x)`). Logic gets unit tests;
  components are tested by what a user sees and does (Testing Library), not by their
  internals. Component tests that need a DOM begin with `// @vitest-environment jsdom`.
- **Import with the `@/` alias** (`@/lib/csv`), not long relative paths. Imports of
  CSS are fine relatively.
- **Version pins:** ESLint is pinned to 9 and TypeScript to 6.0 because
  `typescript-eslint` and `eslint-plugin-jsx-a11y` do not yet support ESLint 10 or
  TypeScript 7. Upgrade them together when the plugins do.

Local setup: `cd frontend && npm install`, then `npm run dev` (http://localhost:5173,
proxying `/api` to the API on :8000) or `npm run build` for the API to serve.

# URS Response

Reads a customer's User Requirement Specification, extracts the individual
requirements, and finds which of them have already been answered - first in a
curated Excel master database, then in a library of previously processed
documents. Reviewers only write responses for what is genuinely new.

This is the **`unlimited-ocr-extraction`** branch: scanned PDFs are read by a
local vision model, so no API key is needed and no data leaves the machine. See
[UNLIMITED_OCR_BRANCH_README.md](UNLIMITED_OCR_BRANCH_README.md) for that
branch's details and [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) for the full
pipeline.

## How a document is read

| Input | Parser |
|---|---|
| `.docx` | **Docling** (default), falling back to python-docx |
| `.docx` deviation list (a table with a "Comment Glatt" column) | Row by row: each requirement with its Glatt answer; internal comments are never read |
| Comments in a `.docx` | Attached to the requirement they stand on; a commented line that was not a requirement becomes one. Any that cannot be placed are listed after the upload |
| Pictures inside a `.docx` | Screenshots of text are read with the text reader in Windows and marked "please check"; drawings are shown beside the answer they belong to |
| `.doc` | Word (COM) converts it to `.docx`, then as above - **needs Microsoft Word on Windows** |
| `.pdf` that contains its text (saved or printed from Word) | Read directly with PyMuPDF, highlighted comments included, in seconds |
| scanned `.pdf`, images | **Baidu Unlimited-OCR**, a local vision-language model |

The upload page accepts only the types above. Excel files are refused with a message:
`UnlimitedOCRProcessor.parse_document` does not read them on this branch.

Switch the Word parser with `DOC_PARSER=python-docx` in `.env` (about 20x
faster, but it cannot see nested tables, so it finds roughly a third fewer
requirements).

## Requirements

- Python 3.13 (what the project is developed on)
- PostgreSQL 16 with the **pgvector** extension
- Microsoft Word, only if you need to open legacy `.doc` files
- About 4 GB of disk for the OCR weights, downloaded on first PDF use. On CPU
  expect roughly 2.5 minutes per page and ~7.6 GB of RAM; a GPU needs ~6 GB of
  free VRAM (see the OCR branch README).

Tesseract and Poppler are **not** needed.

## Setup

1. Create and activate a virtual environment.

   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

2. Install the dependencies. On a CUDA machine install the matching `torch`
   build first (see the comment at the top of `requirements-unlimited-ocr.txt`).

   ```powershell
   pip install -r requirements.txt -r requirements-unlimited-ocr.txt
   ```

3. Create the database and table. Run this once against an empty `urs_gemini`
   database (the name is historical and shared with the Gemini branch):

   ```sql
   CREATE EXTENSION IF NOT EXISTS vector;

   CREATE TABLE requirements (
       id                     serial PRIMARY KEY,
       requirement            text NOT NULL,
       embedding              vector(1024),
       metadata               jsonb,
       document_name          text,
       comments               text,
       matched_document_name  text,
       extraction_type        varchar(50),
       created_at             timestamp DEFAULT CURRENT_TIMESTAMP
   );

   CREATE INDEX requirements_embedding_hnsw
       ON requirements USING hnsw (embedding vector_cosine_ops)
       WITH (m = 16, ef_construction = 64);
   ```

4. Copy `.env.example` to `.env` and set `POSTGRES_PASSWORD` (and the host,
   port, database and user if they differ from the defaults). There is no
   default password by design. The `GEMINI_API_KEY` line in the template is not
   used on this branch.

5. Build the web app once, create the job database, and start everything
   (details in *API and background workers* and *Web app* below), then open
   http://127.0.0.1:8000.

   ```powershell
   cd frontend; npm install; npm run build; cd ..
   python scripts/migrate_jobs_schema.py
   python run_app.py
   ```

## Using it

Open the web app, pick what should happen, and upload a document. It is read in
the background, so the page follows the job and several people can work at once.

- **Extract and match** - results land in three tables: Deviation List (master
  database), Historical Matches (previous documents) and No Match (needs a
  response written). Each table exports to CSV.
- **Extract and store** - saves requirements to the library without matching.
- **Comments and responses** - lists reviewer comments with their authors. Nothing
  is saved.

**Force reprocess** reads a document again even if one with that name is already
stored. The **Documents** page lists everything stored, shows the master database's
size, and opens any document's requirements and comments.

The master database is `data/master_database.xlsm` (sheet `Master_DB`); point
`MASTER_DB_PATH` at a different workbook if needed.

### Teaching it: Correct and Wrong

Each match in the Deviation List and Historical Matches tables has **Correct** and **Wrong** buttons
(press the same one again to take it back). Tick several rows to mark them together. Verdicts are
saved at once and used the next time the document is matched; **Match again now** appears after you
mark something.

What it does with them:

- **Wrong:** that match is never offered again for that requirement. The next best match is used, or
  the requirement goes to No Match.
- **Correct:** that match is used for that requirement as you confirmed it, whatever its score, and
  is labelled "Confirmed by a reviewer".
- **Near-identical requirements follow.** A requirement that is almost word for word one you judged
  (similarity 0.90 or more) gets the same verdict, in any document, and is labelled "Learned from a
  similar requirement". It must also have the same numbers and the same words like *not*, *non*,
  *open/closed*, *manual/automatic*, because the model scores "…and not splash proof" 0.90 against
  "…and splash proof". A different section number does not matter.
- **The accept line moves.** After 30 verdicts on historical matches (at least 5 of each kind), the
  similarity above which a historical match is accepted is set to the lowest value at which your
  verdicts were right 95% of the time, never more than 0.10 below or 0.25 above the configured
  0.60. The match results say when this has happened.

What it does not do: retrain the embedding model, or lower the accept line. You can only judge matches
the system showed you, which are the ones that already passed the line, so the evidence can raise it
but not lower it. A verdict carries the name of the person who was signed in.
After updating, run `python scripts/migrate_jobs_schema.py` once to create the verdict table.

### Speed and scale

Nearly all the time is the embedding model (about 15 texts a second on an 8-core CPU, no GPU), so
the code embeds as little as it can:

- **Matching embeds nothing.** A document is stored, with its vectors, before it is matched. The
  match job reads those vectors back and searches the library with them, over one database
  connection. It used to embed every requirement two or three more times.
- **Storing embeds in batches** (3x faster than one text at a time), and a text already stored in
  any document reuses its stored vector. Uploading a revised copy of a document embeds only what changed.

Measured on a real 333-requirement document with 300,000 requirements (1,000 documents) already in the
library: matching took 5 s, where it took 140 s before, with the same answer for every requirement. A
new document takes about 40 s end to end, of which 24 s is embedding its own text for the first time.
Searching the library stays quick as it grows: 9 ms a requirement at 300,000 rows. The vector index returned the exact best match for 99.7% of requirements and made the
same found/accepted decision for all of them, compared with exact brute-force search.

Embedding cost is paid once per text, when it is stored. Loading a large existing library from scratch
costs about a minute per 900 new requirements. `HNSW_EF_SEARCH` should stay at its default: raising it
to 400 or more makes PostgreSQL scan the whole table instead of using the index (1.2 s a query).

## API and background workers

The web app (React, see *Web app* below) talks to a FastAPI service. Anything slow runs
as a background job in PostgreSQL, so a browser refresh or a crashed worker does
not lose work. See [docs/API_CONTRACT.md](docs/API_CONTRACT.md) for the endpoints.

One-time setup (creates the `urs_jobs` database; it never touches the
requirements database):

```powershell
python scripts/migrate_jobs_schema.py
```

Then start everything with one command:

```powershell
python run_app.py
```

That runs the API and the `ingest`, `match` and `maintenance` workers, restarts any that crash, and
writes each one's output to `logs/<name>.log`. Ctrl+C stops them all, and they stop too if the
launcher is ended abruptly. The `ocr` worker is **on demand**: it is started when a PDF is queued
and stopped `OCR_IDLE_MINUTES` (default 10) after the last one, because the model holds 6+ GB of
RAM. Use `--ocr always` to keep it running or `--ocr off` to never start it (PDFs then wait in the
queue).

To start it whenever you log in to Windows, run `scripts/install_startup_task.ps1` (and `-Remove`
to undo it). It runs as you, not as a system service: converting a `.doc` needs Microsoft Word, which
only works in a signed-in user session.

Or run the pieces yourself, each in its own terminal:

```powershell
python run_api.py                    # http://127.0.0.1:8000
python run_worker.py ingest          # reads uploaded .docx and .doc files
python run_worker.py match           # matches stored documents against the history
python run_worker.py maintenance     # requeues jobs whose worker crashed (always run this)
python run_worker.py ocr             # reads uploaded PDFs; scans need the OCR model, which is slow
```

Each worker process holds one embedding model (about 1.3 GB), shared by everything in
that process, and `ocr` adds the OCR model, so start only what you need.

**The `ocr` worker needs about 7 GB of free RAM on a machine without a GPU.** The weights are
6.2 GB and are read through memory mapping; with too little free memory Windows does not raise an
error but ends the process, taking its other jobs with it. The worker therefore checks first and
fails the job with "Not enough free memory to load the OCR model" instead; close other programs
and upload again. Measured on a 32 GB PC running Java, pgAdmin and WSL: loading worked with
7.3 GB free and crashed with 6.0 GB. Measured on CPU: two pages took 3.4 minutes (about 1.7 minutes
each), after a model load of under 20 seconds. The first run after the model's authors publish an update
downloads the new files, another 6.2 GB, so keep that much disk free.

Use these scripts rather than a bare `uvicorn`: on Windows the default event
loop cannot drive the job queue's async database driver, and `uvicorn` alone hangs
at startup. The API listens on this computer only until `API_HOST` is set (see below).

### Signing in, and opening it to colleagues

Everyone signs in. A person creates their own account on the first page, with their name, an email
address ending in `@glatt.com` (`URS_LOGIN_EMAIL_DOMAIN`) and a password. Their name goes beside
every response and verdict they save. A sign-in lasts 14 days (`URS_SESSION_DAYS`).

Only the ending of the address is checked: no mail is sent, so nothing proves that the person owns
it. Anyone who can open the page can therefore create an account, so keep it on the company network
and look through the accounts now and then. They are managed on the computer that runs the app:

```powershell
python manage_users.py list
python manage_users.py reset-password asha.patel@glatt.com   # they forgot it
python manage_users.py disable asha.patel@glatt.com          # they left: signed out at once
```

To let other computers open the app, put `API_HOST=0.0.0.0` in `.env`, restart it, and allow port
8000 through this computer's firewall for the company network. Colleagues open
`http://<this computer's name>:8000`. Over plain `http` passwords cross the network unencrypted; put
the app behind HTTPS (a reverse proxy with a company certificate) before using it more widely.

### Several people at once

Reading, answering and judging work for everyone at the same time. Each program shares at most
`DB_POOL_SIZE` (10) connections to each database, because PostgreSQL allows 100 in all: with one
for every request, 10 people opening a result together made half the requests fail. Measured on a
16-core PC: 10 people loading 10 requests each at the same moment were all answered, typically in
under 0.8 s, and so were 20. Uploads and matches wait their turn: one Word file is read at a time
(20 to 70 s each) and one match runs at a time (1 to 20 s each).

Reviewers' responses in the result tables are saved on the server as they type and
shared live with everyone viewing the same document; if two people edit the same
response, each is shown the other's version and chooses which to keep.
Every version is kept: a **History** button on a saved response lists who wrote what, and
**Restore this version** brings an overwritten answer back (as a new version, so nothing
is ever rewritten).

Uploaded files wait in `uploads/` (override with `URS_UPLOADS_DIR`) until a worker
has read them; the limit is `MAX_UPLOAD_MB` (default 200).

**Security.** Keep the app on a trusted network. What is built in: everything but the sign-in
itself is refused to anyone not signed in (`api/auth.py`); passwords are stored as salted scrypt
hashes and guessing is limited to 10 tries in 15 minutes for each address and computer;
a request that a page on another website starts (an upload, a match, a live connection) is
refused, because its `Origin` is not the address it was sent to (`api/security.py`); answers
carry `X-Frame-Options`, `nosniff`, `Referrer-Policy` and a Content-Security-Policy; uploads
are checked for type and size and stored under a random name; an uploaded `.doc` is opened in
Word with macros forced off. If the database password or an API key was ever committed, change it:
removing it from a later commit does not remove it from the history.

## Web app (React)

The React front end lives in [frontend/](frontend/). Build it once and the API serves
it, so one address does everything:

```powershell
cd frontend
npm install
npm run build
cd ..
python run_api.py                    # open http://127.0.0.1:8000
```

For front-end work, `npm run dev` serves it on http://localhost:5173 with hot
reload and forwards `/api` to the API on port 8000. `npm run check` runs the
typecheck, linter, formatter check and tests. Conventions are in [CLAUDE.md](CLAUDE.md).

## Command line

```powershell
# Structuring stage only - no model weights, no GPU
python tests/test_unlimited_ocr_extraction.py

# Parse a document and inspect the result without touching the database
python standalone_holistic_extraction_ocr.py "data/samples/G_URS Tablet Coating Machine 1.pdf" --no-db --dump-json reqs.json

# Parse a document and store it
python standalone_holistic_extraction_ocr.py "data/samples/G_URS Tablet Coating Machine 1.pdf" --comments "Initial analysis"
```

## Handing it over to another computer

`python scripts/export_handover.py` packs the committed code, both databases, the kept Word files and an
installer into one zip in `handover/` (gitignored, because it holds customer data). Passwords, keys and
accounts are left out. The person who receives it follows [docs/HANDOVER.md](docs/HANDOVER.md), which is
in the zip as `START_HERE.md`.

## Configuration

Everything is read from `.env` and defaults to the values in
[config.py](config.py). The settings you are most likely to touch:

| Setting | Default | Purpose |
|---|---|---|
| `POSTGRES_PASSWORD` | *(required)* | Database password |
| `POSTGRES_HOST` / `POSTGRES_PORT` | `localhost` / `5433` | Database location |
| `DOC_PARSER` | `docling` | `docling` or `python-docx` |
| `MASTER_DB_THRESHOLD` | `0.58` | Master database match cut-off |
| `HISTORICAL_MATCH_THRESHOLD` | `0.60` | Historical match cut-off |
| `UNLIMITED_OCR_DEVICE` | auto | Force `cpu` or `cuda` |
| `FEEDBACK_INHERIT_SIMILARITY` | `0.90` | How alike two requirements must be (calibrated similarity) for one to inherit a reviewer's verdict on the other |
| `FEEDBACK_LEARN_THRESHOLD` | `1` | Set to `0` to stop verdicts moving the historical accept threshold; individual verdicts still apply |
| `FEEDBACK_TARGET_PRECISION` / `FEEDBACK_MIN_LABELS` / `FEEDBACK_MIN_SUPPORT` | `0.95` / `30` / `10` | Learning the threshold: the share of matches reviewers must have found right, the verdicts needed before it moves, and the matches that must stand behind the chosen score |
| `FEEDBACK_MAX_DROP` / `FEEDBACK_MAX_RISE` | `0.10` / `0.25` | The furthest the learned threshold may move below / above `HISTORICAL_MATCH_THRESHOLD` |
| `HNSW_EF_SEARCH` | `200` | How widely the vector index searches. Keep it below about 300: at 400 and above PostgreSQL stops using the index and each search takes over a second |
| `UNLIMITED_OCR_REVISION` | a fixed commit | The commit of `baidu/Unlimited-OCR` to load. The model's own code is downloaded and run, so this decides which code runs; it is pinned so an upstream change cannot alter it. Use a full 40-character hash. Ignored when `UNLIMITED_OCR_MODEL` is a local folder |
| `UNLIMITED_OCR_MIN_FREE_GB` | `7` | Free RAM the OCR worker requires before loading the model on CPU (`0` turns the check off) |

The full list, with the reasoning behind each threshold, is in
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#11-configuration-reference).

## Repository layout

See [CLAUDE.md](CLAUDE.md) for where new files belong. In short: `api/` is the
HTTP layer, `frontend/` is the React web app, `utils/` is importable library code, `tests/` holds the
automated checks, `scripts/` holds one-off maintenance tools, and `docs/` holds
reference documentation.

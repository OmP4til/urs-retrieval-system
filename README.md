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
| `.doc` | Word (COM) converts it to `.docx`, then as above - **needs Microsoft Word on Windows** |
| `.pdf`, images | **Baidu Unlimited-OCR**, a local vision-language model |

The `.xlsx` / `.xls` options in the uploader are not parsed on this branch:
`UnlimitedOCRProcessor.parse_document` only handles the types above.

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

5. Start the app.

   ```powershell
   streamlit run app/main_ocr.py
   ```

## Using it

Pick a processing mode, upload a document, and the app extracts, stores and
matches in one pass.

- **Extract + Match Requirements** - results land in three tables: Deviation
  List (master database), Historical Matches (previous documents) and No Match
  (needs a response written). Each table exports to CSV.
- **Extract + Store Requirements** - saves requirements to the library without
  matching.
- **Extract Comments & Responses** - lists reviewer comments with their authors
  from a DOCX.

**Force Reprocess** re-extracts a document that is already stored.

The master database is `data/master_database.xlsm` (sheet `Master_DB`); point
`MASTER_DB_PATH` at a different workbook if needed.

## Command line

```powershell
# Structuring stage only - no model weights, no GPU
python tests/test_unlimited_ocr_extraction.py

# Parse a document and inspect the result without touching the database
python standalone_holistic_extraction_ocr.py "data/samples/G_URS Tablet Coating Machine 1.pdf" --no-db --dump-json reqs.json

# Parse a document and store it
python standalone_holistic_extraction_ocr.py "data/samples/G_URS Tablet Coating Machine 1.pdf" --comments "Initial analysis"
```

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

The full list, with the reasoning behind each threshold, is in
[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#11-configuration-reference).

## Repository layout

See [CLAUDE.md](CLAUDE.md) for where new files belong. In short: `app/` is the
Streamlit UI, `utils/` is importable library code, `tests/` holds the
automated checks, `scripts/` holds one-off maintenance tools, and `docs/` holds
reference documentation.

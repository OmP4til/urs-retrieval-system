"""
Configuration for the URS Retrieval System (Unlimited-OCR branch).

Settings are read from the environment, with sensible defaults, so nothing
machine-specific or secret lives in the repository. Copy .env.example to .env
and fill it in.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# Anchored to this file so the app behaves the same whatever the working
# directory is - previously the master database was looked up relative to the
# process, which broke as soon as it was run from anywhere but the root.
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("URS_DATA_DIR", PROJECT_ROOT / "data"))
SAMPLES_DIR = DATA_DIR / "samples"

# Authoritative requirement/response workbook (Master_DB sheet).
MASTER_DB_PATH = Path(os.getenv("MASTER_DB_PATH", DATA_DIR / "master_database.xlsm"))

# --------------------------------------------------------------------------- #
# Word document parser
#
# "docling"     - Docling's structured document model. Reads noticeably more
#                 from nested tables: 365 vs 268 requirements on
#                 Novugen_URS IGL, 331 vs 238 on the GLATT document.
# "python-docx" - the original reader. No extra dependency, ~20x faster
#                 (0.1s vs 2.8s), and the fallback if Docling errors.
#
# Comments are unaffected either way - they are read from the DOCX comment
# parts directly, which Docling does not expose.
# --------------------------------------------------------------------------- #
DOC_PARSER = os.getenv("DOC_PARSER", "docling").strip().lower()

# --------------------------------------------------------------------------- #
# Unlimited-OCR (local model, no API key needed)
# Weights: https://huggingface.co/baidu/Unlimited-OCR (~3.4 GB, BF16)
# --------------------------------------------------------------------------- #
UNLIMITED_OCR_MODEL = os.getenv("UNLIMITED_OCR_MODEL", "baidu/Unlimited-OCR")
# The exact commit of the model repository to load. The model is run with trust_remote_code, so
# its Python files are downloaded and executed: following "main" would let a change upstream run
# new code here, or change the OCR output, without anyone choosing it. This is the commit every
# test and measurement in this project was made on. To move to a newer one, change it here (or set
# UNLIMITED_OCR_REVISION), run a PDF through, and commit the new value. Ignored when
# UNLIMITED_OCR_MODEL is a local folder.
UNLIMITED_OCR_REVISION = os.getenv(
    "UNLIMITED_OCR_REVISION", "17613a82366d5139300f00cf8984aef90dbfe57f")
UNLIMITED_OCR_DEVICE = os.getenv("UNLIMITED_OCR_DEVICE") or None  # "cuda" / "cpu"; auto-detect when None
UNLIMITED_OCR_DPI = int(os.getenv("UNLIMITED_OCR_DPI", "300"))    # PDF rasterisation DPI
UNLIMITED_OCR_IMAGE_MODE = os.getenv("UNLIMITED_OCR_IMAGE_MODE", "base")  # "base" or "gundam"
UNLIMITED_OCR_MAX_LENGTH = int(os.getenv("UNLIMITED_OCR_MAX_LENGTH", "32768"))
UNLIMITED_OCR_CACHE_DIR = os.getenv("UNLIMITED_OCR_CACHE_DIR") or None
# Free RAM (GiB) the OCR weights need on a CPU-only machine. The weights are 6.2 GiB and are read
# through memory mapping: measured, a load with 7.3 GiB free works and one with 6.0 GiB free kills
# the process. Below this, a PDF job fails with a message instead. 0 turns the check off.
UNLIMITED_OCR_MIN_FREE_GB = float(os.getenv("UNLIMITED_OCR_MIN_FREE_GB", "7"))

# --------------------------------------------------------------------------- #
# Matching thresholds
#
# All four are now on ONE calibrated scale (see utils/similarity.py), where an
# unrelated pair of requirements scores about 0 and an exact match scores 1.
# e5-large-v2's raw cosine puts unrelated text at ~0.75 and matches at ~0.95;
# calibration rescales that back to the spread all-mpnet-base-v2 produced, so
# these numbers mean what they look like again.
#
#   calibrated   raw e5 cosine   what it is
#      0.00          <= 0.75     unrelated
#      0.15           0.79       nearest unrelated pairs
#      0.30           0.83       recall floor
#      0.70           0.93       genuine match
#      1.00           1.00       identical text
# --------------------------------------------------------------------------- #
# Table 1 and Table 2 deliberately use different values, because the two
# sources have different score ceilings. Measured over 150 requirements:
#
#   master database (233 curated rows)   median 0.40, max 0.73
#   historical (914 stored requirements) reaches 0.91
#
# The master workbook is short and independently worded, so nothing ever scores
# near-verbatim against it; at 0.80 Table 1 can never populate. The historical
# store contains the documents themselves, so genuine matches reach 0.9+.
#
# Keep master at or below historical. If master were the looser of the two by a
# wide margin it would skim weak matches before the historical search ever ran,
# which is what produced "2 in Table 1, 0 in Table 2".
# 0.58, not 0.70. The master workbook holds deviation descriptions, not
# requirement text, so it is worded differently and its scores top out at 0.73 -
# at 0.70 only two requirements in a 331-requirement coating URS matched.
# Inspected by hand, the 0.58 - 0.70 band is genuine: inlet AHU filters, the
# lifting and positioning device, inlet air temperature, MOC certificates,
# solution tank and stirrer. False pairs start at about 0.56.
MASTER_DB_THRESHOLD = float(os.getenv("MASTER_DB_THRESHOLD", "0.58"))
# Comments are placed by where they stand in the Word file - see
# utils/comment_places.py - so there is no comment similarity
# threshold. A comment that cannot be placed is reported, and left unattached
# rather than guessed onto the nearest requirement.
POSTGRES_SEARCH_THRESHOLD = float(os.getenv("POSTGRES_SEARCH_THRESHOLD", "0.30"))
# 0.60 so genuine paraphrases count, not only near-verbatim text. Embeddings
# retrieve the right requirement well below 0.70 - "easy to reach for servicing
# and upkeep" finds "easily accessible to perform maintenance" at 0.77, while
# "automatically signed out after no activity" finds "automatically log out
# users after a pre-determined period" at only 0.60. The 0.55 - 0.69 band was
# inspected on a 331-requirement URS: 40 requirements, overwhelmingly the same
# requirement reworded. Questionable pairs start below 0.55.
HISTORICAL_MATCH_THRESHOLD = float(os.getenv("HISTORICAL_MATCH_THRESHOLD", "0.60"))

# --------------------------------------------------------------------------- #
# Learning from reviewers' verdicts (utils/feedback.py)
# --------------------------------------------------------------------------- #
# A requirement this alike (calibrated similarity, 1.0 = identical) to one a reviewer judged gets
# the same verdict. High on purpose, and still not enough alone: measured, "closed" vs "open" scores
# 0.78, "locked" vs "unlocked" 0.88, and "...and not splash proof" 0.90 and "non-critical" 0.91 -
# so a verdict is also only inherited when both requirements have the same numbers and the same
# negation / opposite words (utils/feedback.py, same_facts).
FEEDBACK_INHERIT_SIMILARITY = float(os.getenv("FEEDBACK_INHERIT_SIMILARITY", "0.90"))
# Learn the historical accept threshold from verdicts: the lowest score at which reviewers found
# at least this share of matches correct...
FEEDBACK_TARGET_PRECISION = float(os.getenv("FEEDBACK_TARGET_PRECISION", "0.95"))
# ...but only with at least this many verdicts in all (and five of each kind), and this many
# matches behind the chosen score...
FEEDBACK_MIN_LABELS = int(os.getenv("FEEDBACK_MIN_LABELS", "30"))
FEEDBACK_MIN_SUPPORT = int(os.getenv("FEEDBACK_MIN_SUPPORT", "10"))
# ...and never moving the threshold more than this far from HISTORICAL_MATCH_THRESHOLD.
FEEDBACK_MAX_DROP = float(os.getenv("FEEDBACK_MAX_DROP", "0.10"))
FEEDBACK_MAX_RISE = float(os.getenv("FEEDBACK_MAX_RISE", "0.25"))
# Set to 0 to keep the threshold fixed and learn only from the individual verdicts.
FEEDBACK_LEARN_THRESHOLD = os.getenv("FEEDBACK_LEARN_THRESHOLD", "1") not in ("0", "false", "False", "")

# --------------------------------------------------------------------------- #
# Customer and machine type (utils/document_profiles.py)
# --------------------------------------------------------------------------- #
# The machine types offered on the upload screen, in the order shown. Edit this list to change
# them; while it is empty the screen says so and does not ask for one.
MACHINE_TYPES: list = [
]
# A match from the same customer's earlier documents is used ahead of a better scoring one from
# anyone else once it reaches this score (a "Likely match" on screen) and carries a comment, and
# likewise for documents about the same kind of machine. Below it, the best score wins.
CUSTOMER_MATCH_THRESHOLD = float(os.getenv("CUSTOMER_MATCH_THRESHOLD", "0.70"))

# Claude (optional, utils/claude_client.py). Off unless switched on: whatever is sent to it
# leaves this computer. The key is read by the SDK from ANTHROPIC_API_KEY.
CLAUDE_ENABLED = os.getenv("URS_CLAUDE_ENABLED", "false").strip().lower() in ("1", "true", "yes")
CLAUDE_MODEL = os.getenv("URS_CLAUDE_MODEL", "claude-sonnet-5-5")
CLAUDE_EFFORT = os.getenv("URS_CLAUDE_EFFORT", "medium")       # low | medium | high
CLAUDE_MONTHLY_BUDGET_USD = float(os.getenv("URS_CLAUDE_MONTHLY_BUDGET_USD", "50"))

# Embedding cache entries held in memory (~4 KB each).
EMBEDDING_CACHE_SIZE = int(os.getenv("EMBEDDING_CACHE_SIZE", "20000"))

# --------------------------------------------------------------------------- #
# API service (run_api.py). Bound to localhost by default. Set API_HOST=0.0.0.0 to let
# other computers on the company network open the app; everyone has to sign in.
# --------------------------------------------------------------------------- #
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
# Extra names people use to open the app, comma separated (e.g. urs.example.local). localhost,
# this computer's name and plain IP addresses always work; see api/security.py.
ALLOWED_HOSTS = tuple(os.getenv("URS_ALLOWED_HOSTS", "").split(","))
# Database connections each process may hold, for each of the two databases. Requests share
# them; PostgreSQL allows 100 in all.
DB_POOL_SIZE = int(os.getenv("DB_POOL_SIZE", "10"))

# Signing in (utils/accounts.py). Only addresses at this domain can have an account.
LOGIN_EMAIL_DOMAIN = os.getenv("URS_LOGIN_EMAIL_DOMAIN", "glatt.com")
# How long a browser stays signed in.
SESSION_DAYS = float(os.getenv("URS_SESSION_DAYS", "14"))

# --------------------------------------------------------------------------- #
# Uploads accepted by the API. Files wait here until a worker has processed
# them, so this is not a temp directory: it must survive a restart. Not under
# data/, which is for source data rather than runtime state, and gitignored.
# --------------------------------------------------------------------------- #
UPLOADS_DIR = Path(os.getenv("URS_UPLOADS_DIR", PROJECT_ROOT / "uploads"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))

# The built React app (npm run build in frontend/). The API serves it when it exists,
# so one process answers both the pages and /api. During development the Vite dev
# server (npm run dev) is used instead and this folder is not needed.
FRONTEND_DIST = Path(os.getenv("URS_FRONTEND_DIST", PROJECT_ROOT / "frontend" / "dist"))

# run_app.py: where each program's output goes, and how long the OCR worker (6+ GB of RAM)
# stays up after its last PDF before it is stopped to give the memory back.
LOG_DIR = Path(os.getenv("URS_LOG_DIR", PROJECT_ROOT / "logs"))
OCR_IDLE_MINUTES = float(os.getenv("OCR_IDLE_MINUTES", "10"))

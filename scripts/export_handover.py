#!/usr/bin/env python3
"""
Pack the application and its data into one file that somebody else can install elsewhere.

    python scripts/export_handover.py

Writes ``handover/URS-Response-handover-<date>.zip`` (gitignored: it holds customer data):

- the code as committed, with the web app already built
- a dump of both databases, without anyone's account or sign-in
- the customers' Word files the app kept, which "Download with responses" needs
- the pgvector files for PostgreSQL on Windows, and the exact package versions in use
- ``install.ps1`` and ``START_HERE.md`` for the person who receives it

It only reads the databases. It stops, and leaves no file, if a password or key from .env is
found in anything it packed. Run it on the computer that runs PostgreSQL.
"""

import datetime
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psycopg
from dotenv import dotenv_values

from config import UPLOADS_DIR
from utils.db_config import JOBS_DB_NAME, connection_params, conninfo, jobs_conninfo

FOLDER = "URS-Response"
# People make their own account at the new place; nobody's password hash or sign-in travels.
PRIVATE_TABLES = ("app_users", "app_sessions")
# In the repository but of no use elsewhere: this computer's editor files and an index no code reads.
LEFT_OUT = (".claude", ".vs", "data/vectorstore")
COUNTED = {"requirements": ("requirements",),
           "jobs": ("requirement_responses", "match_feedback", "job_results", "abbreviations")}
PGVECTOR_LICENSE = """pgvector (https://github.com/pgvector/pgvector) is distributed under the PostgreSQL License.

Portions Copyright (c) 1996-2025, PostgreSQL Global Development Group

Portions Copyright (c) 1994, The Regents of the University of California

Permission to use, copy, modify, and distribute this software and its documentation for any
purpose, without fee, and without a written agreement is hereby granted, provided that the above
copyright notice and this paragraph and the following two paragraphs appear in all copies.

IN NO EVENT SHALL THE UNIVERSITY OF CALIFORNIA BE LIABLE TO ANY PARTY FOR DIRECT, INDIRECT,
SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, INCLUDING LOST PROFITS, ARISING OUT OF THE USE OF
THIS SOFTWARE AND ITS DOCUMENTATION, EVEN IF THE UNIVERSITY OF CALIFORNIA HAS BEEN ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

THE UNIVERSITY OF CALIFORNIA SPECIFICALLY DISCLAIMS ANY WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. THE SOFTWARE
PROVIDED HEREUNDER IS ON AN "AS IS" BASIS, AND THE UNIVERSITY OF CALIFORNIA HAS NO OBLIGATIONS TO
PROVIDE MAINTENANCE, SUPPORT, UPDATES, ENHANCEMENTS, OR MODIFICATIONS.
"""


def run(*command, **options) -> bytes:
    return subprocess.run([str(part) for part in command], check=True,
                          stdout=subprocess.PIPE, **options).stdout


def copy_code(target: Path) -> str:
    """The committed files, so nothing half-finished or untracked is handed over."""
    if run("git", "status", "--porcelain", "--untracked-files=no", cwd=ROOT).strip():
        sys.exit("There are uncommitted changes. Commit them first: the package is made from the last commit.")
    archive = run("git", "archive", "--format=tar", "HEAD", cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")
    for folder in LEFT_OUT:
        shutil.rmtree(target / folder, ignore_errors=True)
    shutil.copy2(ROOT / "scripts" / "install_handover.ps1", target / "install.ps1")
    shutil.copy2(ROOT / "docs" / "HANDOVER.md", target / "START_HERE.md")
    return run("git", "rev-parse", "--short", "HEAD", cwd=ROOT).decode().strip()


def build_web_app(target: Path) -> None:
    """Built here so the new computer does not need Node.js."""
    run(shutil.which("npm"), "run", "build", "--", "--outDir", target / "frontend" / "dist",
        "--emptyOutDir", cwd=ROOT / "frontend")


def postgres_folder() -> Path:
    with psycopg.connect(conninfo()) as conn:
        folder = Path(conn.execute("SHOW data_directory").fetchone()[0]).parent
    if not (folder / "bin" / "pg_dump.exe").is_file():
        sys.exit(f"pg_dump was not found in {folder / 'bin'}. Run this on the computer that runs PostgreSQL.")
    return folder


def dump(postgres: Path, database: str, file: Path, leave_empty=()) -> None:
    p = connection_params(database)
    run(postgres / "bin" / "pg_dump.exe", "--format=custom", "--no-owner", "--no-privileges",
        *(f"--exclude-table-data={table}" for table in leave_empty),
        "--host", p["host"], "--port", p["port"], "--username", p["user"], "--file", file, database,
        env={**os.environ, "PGPASSWORD": p["password"]})


def counts() -> dict:
    """What the installer compares with, to show that everything arrived."""
    found = {}
    for name, connect_to in (("requirements", conninfo()), ("jobs", jobs_conninfo())):
        with psycopg.connect(connect_to) as conn:
            found[name] = {table: conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                           for table in COUNTED[name]}
    return found


def copy_kept_files(target: Path) -> int:
    with psycopg.connect(jobs_conninfo()) as conn:
        paths = [row[0] for row in conn.execute("SELECT path FROM document_files")]
    copied = 0
    for path in paths:
        source = Path(UPLOADS_DIR) / path
        if source.is_file():
            (target / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target / path)
            copied += 1
    return copied


def copy_pgvector(postgres: Path, target: Path) -> None:
    extension = target / "share" / "extension"
    extension.mkdir(parents=True)
    (target / "lib").mkdir()
    shutil.copy2(postgres / "lib" / "vector.dll", target / "lib")
    for file in (postgres / "share" / "extension").glob("vector*"):
        shutil.copy2(file, extension)
    (target / "LICENSE.txt").write_text(PGVECTOR_LICENSE, encoding="utf-8")


def find_secrets(folder: Path, postgres: Path) -> list:
    """Files holding a password, key or token from this computer's .env."""
    secrets = {name: (value.encode(), value.encode("utf-16-le")) for name, value in dotenv_values(ROOT / ".env").items()
               if value and len(value) >= 6 and re.search("PASSWORD|KEY|TOKEN|SECRET|DATABASE_URL", name)}
    found = []
    for file in (f for f in folder.rglob("*") if f.is_file()):
        content = file.read_bytes()
        if file.suffix == ".dump":                              # compressed: look at what is inside
            content = run(postgres / "bin" / "pg_restore.exe", "--file=-", file)
        found += [f"{name} in {file.relative_to(folder)}" for name, forms in secrets.items()
                  if any(form in content for form in forms)]
    return found


def main() -> None:
    today = datetime.date.today().isoformat()
    output = ROOT / "handover" / f"URS-Response-handover-{today}.zip"
    postgres = postgres_folder()
    with tempfile.TemporaryDirectory() as temp:
        app = Path(temp) / FOLDER
        app.mkdir()
        commit = copy_code(app)
        print(f"code: commit {commit}")
        build_web_app(app)
        print("web app: built")

        extras = app / "handover"
        extras.mkdir()
        expected = counts()
        dump(postgres, connection_params()["database"], extras / "requirements.dump")
        dump(postgres, JOBS_DB_NAME, extras / "jobs.dump", leave_empty=PRIVATE_TABLES)
        print(f"databases: {expected}")
        print(f"kept Word files: {copy_kept_files(app / 'uploads')}")

        with psycopg.connect(conninfo()) as conn:
            major = conn.info.server_version // 10000
        copy_pgvector(postgres, extras / "pgvector")
        (extras / "constraints.txt").write_bytes(run(sys.executable, "-m", "pip", "freeze"))
        (extras / "contents.json").write_text(json.dumps(
            {"made": today, "commit": commit, "postgres_major": major, "rows": expected}, indent=2),
            encoding="utf-8")

        found = find_secrets(app, postgres)
        if found:
            sys.exit("Nothing was written. These hold a secret from .env:\n  " + "\n  ".join(found))
        print("secrets from .env: none found")

        output.parent.mkdir(exist_ok=True)
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as package:
            for file in sorted(app.rglob("*")):
                if file.is_file():
                    package.write(file, file.relative_to(temp))
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    print(f"\n{output}\n{output.stat().st_size / 1e6:.1f} MB   SHA-256 {digest}")


if __name__ == "__main__":
    main()

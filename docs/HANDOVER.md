# URS Response: installing it on a new computer

This package holds the application, both databases, the master workbook and the Word files that
customers sent. **It contains confidential customer data**, so store and pass it on accordingly.

No passwords, keys or user accounts are included. You choose your own.

## 1. Install these first

| What | Notes |
|---|---|
| Windows 10/11 or Windows Server, 64-bit | 16 GB of memory at least; 32 GB if you will read scanned PDFs. 25 GB of free disk |
| [Python 3.13](https://www.python.org/downloads/windows/) | The 64-bit installer. Tick "Add python.exe to PATH" |
| [PostgreSQL 16](https://www.enterprisedb.com/downloads/postgres-postgresql-downloads) | Remember the password you give the `postgres` user. Stack Builder is not needed |
| Microsoft Word | Only to read old `.doc` files. `.docx` and PDF work without it |

The computer needs the internet while installing, and once more when the first PDF is read.

## 2. Install the application

Unpack the zip so that this file is at `C:\URS-Response\START_HERE.md` (keep the path short). Open
PowerShell and run:

```powershell
cd C:\URS-Response
powershell -ExecutionPolicy Bypass -File install.ps1
```

It asks for the PostgreSQL password, then adds the pgvector extension, restores the databases, writes
the settings to `.env` and downloads the packages and the matching model (several GB). Windows may ask
for permission to add files to the PostgreSQL folder. If something fails, fix what it says and run the
same command again: what is already done is left alone.

If PostgreSQL runs on a different server, install PostgreSQL 16 and
[pgvector](https://github.com/pgvector/pgvector) there, and add `-PgHost <server> -PgPort <port>`. This
computer still needs the PostgreSQL command line tools.

## 3. Start it

```powershell
venv\Scripts\python.exe run_app.py
```

Open http://localhost:8000 and create your account. The email address must end in `@glatt.com`; for
another company, put `URS_LOGIN_EMAIL_DOMAIN=example.com` in `.env` first. Ctrl+C stops the application.

- **Start it when you log in to Windows:** `powershell -ExecutionPolicy Bypass -File scripts\install_startup_task.ps1`
- **Let colleagues open it:** put `API_HOST=0.0.0.0` in `.env`, restart it, and allow port 8000 through the
  firewall for the company network only. They open `http://<this computer's name>:8000`.
- **Someone forgot their password:** `venv\Scripts\python.exe manage_users.py reset-password name@glatt.com`
- **Something does not work:** the `logs` folder has one file for each part of the application.

The first scanned PDF downloads the reading model (6.2 GB) and then takes about two minutes a page
without a graphics card.

## 4. Back it up

Everything people enter is in the two databases, `urs_gemini` and `urs_jobs`. Back up both, and the
`uploads` folder, regularly. After the installation works, delete the zip and the `handover` folder, or
keep them somewhere safe.

## Where to read on

`README.md` explains the application and its settings, `docs/HOW_IT_WORKS.md` how matching works, and
`CLAUDE.md` the rules the code follows.

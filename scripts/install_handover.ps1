<#
.SYNOPSIS
  Install URS Response from a handover package: databases, settings and Python packages.

.DESCRIPTION
  Run it from the unpacked folder, where it is called install.ps1. START_HERE.md says what to
  install first. It is safe to run again: a database that is already there is left as it is, and
  so is an existing .env.

    powershell -ExecutionPolicy Bypass -File install.ps1
    powershell -ExecutionPolicy Bypass -File install.ps1 -PgHost dbserver -PgPort 5432

  It asks for the PostgreSQL password, unless the environment variable PGPASSWORD holds it.
#>
[CmdletBinding()]
param(
    [string]$PgHost = 'localhost',
    [int]$PgPort = 0,                               # 0: the port of the PostgreSQL found here
    [string]$PgUser = 'postgres',
    [string]$PgRoot = '',                           # e.g. C:\Program Files\PostgreSQL\16
    [string]$RequirementsDb = 'urs_gemini',
    [string]$JobsDb = 'urs_jobs'
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$package = Join-Path $root 'handover'
if (-not (Test-Path (Join-Path $package 'contents.json'))) {
    throw 'Run this from an unpacked handover package, where it is called install.ps1.'
}
$contents = Get-Content (Join-Path $package 'contents.json') -Raw | ConvertFrom-Json
foreach ($name in $RequirementsDb, $JobsDb) {
    if ($name -cnotmatch '^[a-z_][a-z0-9_]*$') { throw "Use small letters, digits and _ in a database name, not '$name'." }
}
if ($root.Length -gt 80) { throw 'This folder is too deep for Windows. Unpack it somewhere short, such as C:\URS-Response.' }

function Write-Step([string]$text) { Write-Host "`n== $text" -ForegroundColor Cyan }

# --- What has to be installed already ---------------------------------------------------------
Write-Step 'Looking for Python 3.13 and PostgreSQL'
$python = $null
foreach ($candidate in @(@('py', '-3.13'), @('python'))) {
    if ($python -or -not (Get-Command $candidate[0] -ErrorAction SilentlyContinue)) { continue }
    $options = @($candidate | Select-Object -Skip 1)
    $answer = & $candidate[0] @options -c 'import sys; print(sys.version_info[:2] == (3, 13), sys.executable)'
    if ($LASTEXITCODE -eq 0 -and "$answer" -like 'True *') { $python = "$answer".Substring(5) }
}
if (-not $python) { throw 'Python 3.13 was not found. Install it from https://www.python.org/downloads/ and run this again.' }
Write-Host "Python: $python"

$registry = 'HKLM:\SOFTWARE\PostgreSQL'
if (-not $PgRoot -and (Test-Path "$registry\Installations")) {
    $found = @(Get-ChildItem "$registry\Installations" | ForEach-Object {
        $base = $_.GetValue('Base Directory')
        if ($base -and (Test-Path (Join-Path $base 'bin\pg_restore.exe'))) {
            [pscustomobject]@{ Base = $base; Key = $_.PSChildName; Major = [int](($_.GetValue('Version') -split '\.')[0]) }
        }
    })
    # The version the package was made with if it is there, otherwise the newest.
    $chosen = $found | Sort-Object @{ Expression = { $_.Major -eq $contents.postgres_major }; Descending = $true },
                                   @{ Expression = 'Major'; Descending = $true } | Select-Object -First 1
    if ($chosen) {
        $PgRoot = $chosen.Base
        $service = Get-Item "$registry\Services\$($chosen.Key)" -ErrorAction SilentlyContinue
        if ($PgPort -eq 0 -and $service -and $PgHost -eq 'localhost') { $PgPort = $service.GetValue('Port') }
    }
}
if (-not $PgRoot -or -not (Test-Path (Join-Path $PgRoot 'bin\pg_restore.exe'))) {
    throw "PostgreSQL was not found. Install version $($contents.postgres_major) (START_HERE.md), or give its folder with -PgRoot."
}
if ($PgPort -eq 0) { $PgPort = 5432 }
Write-Host "PostgreSQL: $PgRoot, using ${PgHost}:$PgPort"

if (-not $env:PGPASSWORD) {
    $typed = Read-Host "Password of the PostgreSQL user '$PgUser'" -AsSecureString
    $env:PGPASSWORD = (New-Object System.Net.NetworkCredential('', $typed)).Password
}
if ($env:PGPASSWORD -match '\$\{') { throw 'The settings file cannot hold a password containing ${. Use another one.' }

function Invoke-Sql([string]$database, [string]$sql) {
    $result = & (Join-Path $PgRoot 'bin\psql.exe') -w -h $PgHost -p $PgPort -U $PgUser -d $database -tAX -v ON_ERROR_STOP=1 -c $sql
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL refused that; its message is above.' }
    return "$result".Trim()
}

$major = [int][math]::Floor([int](Invoke-Sql 'postgres' 'SHOW server_version_num') / 10000)
if ($major -lt $contents.postgres_major) {
    throw "The server runs PostgreSQL $major. This package needs $($contents.postgres_major) or newer."
}

# --- pgvector, which PostgreSQL's own installer does not include ------------------------------
if ((Invoke-Sql 'postgres' "SELECT count(*) FROM pg_available_extensions WHERE name = 'vector'") -eq '0') {
    Write-Step 'Adding the pgvector extension to PostgreSQL'
    if ($PgHost -notin 'localhost', '127.0.0.1' -or $major -ne $contents.postgres_major) {
        throw "Install pgvector on the database server first (https://github.com/pgvector/pgvector). The copy in handover\pgvector fits only PostgreSQL $($contents.postgres_major) on Windows."
    }
    $from = Join-Path $package 'pgvector'
    $copy = "`$ErrorActionPreference = 'Stop'; " +
            "Copy-Item -Path '$from\lib\*' -Destination '$PgRoot\lib' -Force; " +
            "Copy-Item -Path '$from\share\extension\*' -Destination '$PgRoot\share\extension' -Force"
    try { & ([scriptblock]::Create($copy)) }
    catch {
        Write-Host 'Windows will ask for permission to add the files to the PostgreSQL folder.'
        $encoded = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($copy))
        Start-Process powershell.exe -Verb RunAs -Wait -ArgumentList '-NoProfile', '-EncodedCommand', $encoded
    }
    if ((Invoke-Sql 'postgres' "SELECT count(*) FROM pg_available_extensions WHERE name = 'vector'") -eq '0') {
        throw "pgvector could not be added. Copy the folders in $from into $PgRoot yourself, then run this again."
    }
}

# --- The two databases ------------------------------------------------------------------------
function Restore-Database([string]$database, [string]$file, [string]$table) {
    if ((Invoke-Sql 'postgres' "SELECT count(*) FROM pg_database WHERE datname = '$database'") -eq '0') {
        Invoke-Sql 'postgres' "CREATE DATABASE $database ENCODING 'UTF8' TEMPLATE template0" | Out-Null
    } elseif ((Invoke-Sql $database "SELECT to_regclass('public.$table') IS NOT NULL") -eq 't') {
        Write-Host "${database}: already there, left as it is"
        return
    }
    # All or nothing, so a failed restore can simply be run again.
    & (Join-Path $PgRoot 'bin\pg_restore.exe') -w -h $PgHost -p $PgPort -U $PgUser -d $database `
        --no-owner --no-privileges --single-transaction (Join-Path $package $file)
    if ($LASTEXITCODE -ne 0) { throw "Restoring $database failed; the message is above. Nothing was kept." }
    Write-Host "${database}: restored"
}
Write-Step 'Restoring the databases'
Restore-Database $RequirementsDb 'requirements.dump' 'requirements'
Restore-Database $JobsDb 'jobs.dump' 'procrastinate_jobs'
foreach ($part in @($RequirementsDb, $contents.rows.requirements), @($JobsDb, $contents.rows.jobs)) {
    foreach ($table in $part[1].PSObject.Properties) {
        $rows = Invoke-Sql $part[0] "SELECT count(*) FROM $($table.Name)"
        Write-Host ("  {0,-24} {1,6} rows, {2} in the package" -f $table.Name, $rows, $table.Value)
    }
}

# --- Settings ---------------------------------------------------------------------------------
Write-Step 'Writing the settings (.env)'
$settings = Join-Path $root '.env'
if (Test-Path $settings) {
    Write-Host 'There is already a .env; it was left as it is.'
} else {
    $quoted = "'" + $env:PGPASSWORD.Replace('\', '\\').Replace("'", "\'") + "'"
    $lines = "# Written by install.ps1. Every other setting is described in .env.example.",
             "POSTGRES_HOST=$PgHost", "POSTGRES_PORT=$PgPort", "POSTGRES_DB=$RequirementsDb", "JOBS_DB=$JobsDb",
             "POSTGRES_USER=$PgUser", "POSTGRES_PASSWORD=$quoted", ''
    [IO.File]::WriteAllText($settings, ($lines -join "`r`n"), (New-Object Text.UTF8Encoding $false))
    Write-Host 'Written.'
}

# --- Python packages and the matching model ---------------------------------------------------
Write-Step 'Installing the Python packages (a few GB; this is the slow part)'
$venv = Join-Path $root 'venv\Scripts\python.exe'
if (-not (Test-Path $venv)) {
    & $python -m venv (Join-Path $root 'venv')
    if ($LASTEXITCODE -ne 0) { throw 'The virtual environment could not be created.' }
}
& $venv -m pip install --disable-pip-version-check --quiet -r (Join-Path $root 'requirements.txt') `
    -r (Join-Path $root 'requirements-unlimited-ocr.txt') -c (Join-Path $package 'constraints.txt')
if ($LASTEXITCODE -ne 0) { throw 'Installing the packages failed; the message is above. Check the internet connection and run this again.' }

Write-Step 'Checking the database from the application'
& $venv (Join-Path $root 'scripts\migrate_jobs_schema.py')
if ($LASTEXITCODE -ne 0) { throw 'The application could not use the database. Check .env against the settings used here.' }

Write-Step 'Downloading the matching model (1.3 GB, once)'
Push-Location $root
try { & $venv -c 'from utils.embedding_model import get_embedding_model; get_embedding_model(); print(''The model is ready.'')' }
finally { Pop-Location }
if ($LASTEXITCODE -ne 0) { throw 'The model could not be loaded. Check the internet connection and run this again.' }

Write-Host "`nInstalled. Start it with:  venv\Scripts\python.exe run_app.py" -ForegroundColor Green
Write-Host 'Then open http://localhost:8000 and create your account.'

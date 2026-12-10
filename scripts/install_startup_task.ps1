<#
.SYNOPSIS
  Start URS Response automatically when you log in to Windows (and stop it when you log out).

.DESCRIPTION
  Registers a Task Scheduler task that runs run_app.py as the current user at logon. It runs as
  you, not as a system service, on purpose: converting a legacy .doc needs Microsoft Word, which
  does not work outside a signed-in user session, and the OCR model is cached under your profile.

    .\scripts\install_startup_task.ps1            # install (or replace) the task
    .\scripts\install_startup_task.ps1 -Remove    # remove it
    .\scripts\install_startup_task.ps1 -Ocr always

  The task is not started until the next logon; start it now with:  Start-ScheduledTask -TaskName "URS Response"
#>
[CmdletBinding()]
param(
    [switch]$Remove,
    [ValidateSet('on-demand', 'always', 'off')][string]$Ocr = 'on-demand',
    [string]$TaskName = 'URS Response'
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

if ($Remove) {
    if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Output "Removed the task '$TaskName'."
    } else {
        Write-Output "There is no task named '$TaskName'."
    }
    return
}

$python = Join-Path $root 'venv\Scripts\pythonw.exe'     # no console window
if (-not (Test-Path $python)) { throw "Cannot find $python. Create the virtual environment first." }

$user = "$env:USERDOMAIN\$env:USERNAME"
$action = New-ScheduledTaskAction -Execute $python -Argument "run_app.py --ocr $Ocr" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Description 'URS Response: the API and its workers (run_app.py)' -Force | Out-Null

Write-Output "Installed '$TaskName': runs at logon as $user with --ocr $Ocr. Logs: $(Join-Path $root 'logs')"
Write-Output "Start it now with:  Start-ScheduledTask -TaskName '$TaskName'"

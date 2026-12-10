"""
Run several programs as one: start them, restart them when they die, stop them together.

``run_app.py`` uses this to run the API and the workers. It is library code so that the
restart and on-demand rules can be tested with cheap stand-in programs.

Three rules matter here:

* A program that dies is started again, waiting longer each time it dies young (2, 4, 8 ...
  up to a minute) and starting afresh once it has stayed up for a minute, so a program
  that cannot start does not spin and one that crashes now and then recovers quickly.
* An *on-demand* program runs only while there is work for it. The OCR worker holds 6+ GB
  of RAM once it has read a PDF, so it is started when a PDF is queued and stopped after a
  quiet spell.
* Children die with the supervisor. Windows does not stop a process's children when it
  stops, and Task Scheduler ends a task abruptly, so the children are put in a job object
  that the system closes, and kills them, when the supervisor goes.
"""

import ctypes
import logging
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

MAX_LOG_BYTES = 10 * 1024 * 1024
CREATE_NO_WINDOW = 0x08000000


@dataclass
class Program:
    """One program to keep running. ``args`` is the whole command line."""
    name: str
    args: Sequence[str]
    on_demand: bool = False         # run only while wanted()[name] is true


# --------------------------------------------------------------------------- #
# Children die with us (Windows job object)
# --------------------------------------------------------------------------- #
class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class KillWithParent:
    """A job object that kills every process put in it when this process ends, however it ends."""

    def __init__(self):
        self.handle = None
        if os.name != "nt":
            return
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._k32 = k32
        handle = k32.CreateJobObjectW(None, None)
        if not handle:
            logger.warning("Could not create a job object; children will not die with the launcher")
            return
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(handle, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                                           ctypes.byref(info), ctypes.sizeof(info)):
            logger.warning("Could not configure the job object; children will not die with the launcher")
            return
        self.handle = handle

    def adopt(self, process: "subprocess.Popen") -> bool:
        """Put a started child in the job. False (and a warning) if that is not possible."""
        if not self.handle:
            return False
        if not self._k32.AssignProcessToJobObject(self.handle, int(process._handle)):
            logger.warning("Could not add pid %s to the job object", process.pid)
            return False
        return True


# --------------------------------------------------------------------------- #
# The supervisor
# --------------------------------------------------------------------------- #
class _State:
    def __init__(self, program: Program):
        self.program = program
        self.process: Optional["subprocess.Popen"] = None
        self.log_file = None
        self.started_at = 0.0
        self.next_start = 0.0
        self.delay = 0.0
        self.restarts = 0
        self.last_wanted = 0.0
        self.wanted_checked = -1e9
        self.wanted = False


class Supervisor:
    """
    Keep ``programs`` running. Call ``run()`` to block until ``stop()``, or drive ``poll()`` by hand.

    ``wanted`` maps an on-demand program's name to a function saying whether there is work for it.
    ``clock`` and ``popen`` can be replaced for tests.
    """

    def __init__(self, programs: Sequence[Program], log_dir, *,
                 wanted: Optional[Dict[str, Callable[[], bool]]] = None,
                 idle_seconds: float = 600.0, check_every: float = 5.0,
                 restart_delay: float = 2.0, max_delay: float = 60.0, stable_after: float = 60.0,
                 clock: Callable[[], float] = time.monotonic, popen=subprocess.Popen,
                 job: Optional[KillWithParent] = None, cwd=None):
        self.states = [_State(p) for p in programs]
        self.log_dir = Path(log_dir)
        self.wanted = wanted or {}
        self.idle_seconds, self.check_every = idle_seconds, check_every
        self.restart_delay, self.max_delay, self.stable_after = restart_delay, max_delay, stable_after
        self.clock, self.popen, self.cwd = clock, popen, cwd
        self.job = job if job is not None else KillWithParent()
        self._stop = threading.Event()
        for state in self.states:
            if state.program.on_demand and state.program.name not in self.wanted:
                raise ValueError(f"on-demand program {state.program.name!r} has no wanted() function")

    # -- one pass -------------------------------------------------------------
    def poll(self) -> None:
        now = self.clock()
        for state in self.states:
            self._notice_exit(state, now)
            if state.program.on_demand:
                self._poll_on_demand(state, now)
            elif state.process is None and now >= state.next_start:
                self._start(state, now)

    def _poll_on_demand(self, state: _State, now: float) -> None:
        if now - state.wanted_checked >= self.check_every:
            state.wanted_checked = now
            try:
                state.wanted = bool(self.wanted[state.program.name]())
            except Exception as exc:                      # a database blip must not stop or start anything
                logger.warning("Could not tell whether %s has work: %s", state.program.name, exc)
            else:
                if state.wanted:
                    state.last_wanted = now
        if state.process is None:
            if state.wanted and now >= state.next_start:
                logger.info("%s has work: starting it", state.program.name)
                self._start(state, now)
        elif not state.wanted and now - state.last_wanted >= self.idle_seconds:
            logger.info("%s has been idle for %.0f s: stopping it to free its memory",
                        state.program.name, now - state.last_wanted)
            self._terminate(state)
            state.delay, state.next_start = 0.0, 0.0

    def _notice_exit(self, state: _State, now: float) -> None:
        process = state.process
        if process is None or process.poll() is None:
            return
        uptime = now - state.started_at
        logger.warning("%s exited with code %s after %.0f s", state.program.name, process.returncode, uptime)
        self._close_log(state)
        state.process = None
        if uptime >= self.stable_after:
            state.delay = self.restart_delay
        else:
            state.delay = min(self.max_delay, state.delay * 2 if state.delay else self.restart_delay)
        state.next_start = now + state.delay
        logger.info("%s will be restarted in %.0f s", state.program.name, state.delay)

    # -- starting and stopping ----------------------------------------------------
    def _start(self, state: _State, now: float) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / f"{state.program.name}.log"
        if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
            path.replace(path.with_suffix(".log.1"))
        state.log_file = open(path, "ab")
        state.log_file.write(f"\n===== starting {state.program.name} at {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n".encode())
        state.log_file.flush()
        try:
            state.process = self.popen(
                list(state.program.args), stdout=state.log_file, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, cwd=self.cwd,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
        except OSError as exc:
            logger.error("Could not start %s: %s", state.program.name, exc)
            self._close_log(state)
            state.delay = min(self.max_delay, state.delay * 2 if state.delay else self.restart_delay)
            state.next_start = now + state.delay
            return
        self.job.adopt(state.process)
        state.started_at, state.restarts = now, state.restarts + 1
        logger.info("started %s (pid %s)", state.program.name, state.process.pid)

    def _terminate(self, state: _State, wait: float = 5.0) -> None:
        process = state.process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        state.process = None
        self._close_log(state)

    @staticmethod
    def _close_log(state: _State) -> None:
        if state.log_file is not None:
            state.log_file.close()
            state.log_file = None

    # -- running ---------------------------------------------------------------------------
    def run(self, tick: float = 1.0) -> None:
        """Block, polling every ``tick`` seconds, until ``stop()`` is called. Stops every child on the way out."""
        try:
            while not self._stop.is_set():
                self.poll()
                self._stop.wait(tick)
        finally:
            self.stop_all()

    def stop(self) -> None:
        self._stop.set()

    def stop_all(self) -> None:
        for state in self.states:
            self._terminate(state)

    def status(self) -> List[dict]:
        now = self.clock()
        return [{"name": s.program.name, "running": s.process is not None and s.process.poll() is None,
                 "pid": s.process.pid if s.process else None, "starts": s.restarts,
                 "on_demand": s.program.on_demand,
                 "uptime": round(now - s.started_at) if s.process else 0} for s in self.states]


# --------------------------------------------------------------------------- #
# Helpers for run_app.py
# --------------------------------------------------------------------------- #
def queued_jobs(queue: str) -> int:
    """How many jobs on ``queue`` are waiting or running, read from the job database."""
    import psycopg
    from utils.db_config import jobs_conninfo
    with psycopg.connect(jobs_conninfo(), connect_timeout=5) as connection:
        row = connection.execute(
            "SELECT count(*) FROM procrastinate_jobs WHERE queue_name = %s AND status IN ('todo', 'doing')",
            (queue,)).fetchone()
    return int(row[0])


def console_python(executable: Optional[str] = None) -> str:
    """The python.exe to run children with: pythonw has no console, so its children would have none either."""
    executable = executable or sys.executable
    path = Path(executable)
    if path.name.lower() == "pythonw.exe":
        sibling = path.with_name("python.exe")
        if sibling.exists():
            return str(sibling)
    return executable

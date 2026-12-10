#!/usr/bin/env python3
"""
Run the whole application: the API and the workers, in one command.

    python run_app.py                   # API + ingest + match + maintenance; OCR when a PDF is queued
    python run_app.py --ocr always      # keep the OCR worker running too (needs ~7 GB of free RAM)
    python run_app.py --ocr off         # never start it; PDF uploads wait in the queue

Every program's output goes to ``logs/<name>.log``. A program that dies is started again, and
Ctrl+C (or ending this process) stops them all. The OCR worker is on demand by default: it is
started when a PDF is waiting and stopped ``OCR_IDLE_MINUTES`` after the last one, because the
model holds 6+ GB of RAM once loaded.

To start it when you log in to Windows, see scripts/install_startup_task.ps1.
"""

import argparse
import logging
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import API_HOST, API_PORT, LOG_DIR, OCR_IDLE_MINUTES
from utils.supervisor import Program, Supervisor, console_python, queued_jobs

logger = logging.getLogger("run_app")


def build_programs(ocr: str):
    """The programs to run, and the on-demand check for each that needs one."""
    python = console_python()
    programs = [Program("api", [python, str(ROOT / "run_api.py")])]
    for worker in ("ingest", "match", "maintenance"):
        programs.append(Program(worker, [python, str(ROOT / "run_worker.py"), worker]))
    wanted = {}
    if ocr != "off":
        on_demand = ocr == "on-demand"
        programs.append(Program("ocr", [python, str(ROOT / "run_worker.py"), "ocr"], on_demand=on_demand))
        if on_demand:
            wanted["ocr"] = lambda: queued_jobs("ocr") > 0
    return programs, wanted


def announce_when_ready(url: str, timeout: float = 180.0) -> None:
    """Say once, in the log, when the API answers."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=3):
                logger.info("Ready: %s", url)
                return
        except OSError:
            time.sleep(2)
    logger.warning("The API has not answered at %s after %.0f s; see %s", url, timeout, LOG_DIR / "api.log")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ocr", choices=("on-demand", "always", "off"), default="on-demand",
                        help="when the OCR worker runs (default: only while a PDF is queued)")
    parser.add_argument("--idle-minutes", type=float, default=OCR_IDLE_MINUTES,
                        help="minutes the on-demand OCR worker stays up after its last job")
    args = parser.parse_args(argv)

    handlers = [logging.FileHandler(LOG_DIR / "run_app.log", encoding="utf-8")] if _make_log_dir() else []
    if sys.stderr is not None:                      # pythonw has no console
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers)

    programs, wanted = build_programs(args.ocr)
    supervisor = Supervisor(programs, LOG_DIR, wanted=wanted, idle_seconds=args.idle_minutes * 60, cwd=str(ROOT))

    url = f"http://{API_HOST}:{API_PORT}"
    logger.info("Starting %s. Output is in %s", ", ".join(p.name for p in programs), LOG_DIR)
    if args.ocr == "on-demand":
        logger.info("The OCR worker starts when a PDF is queued and stops %.0f min after the last one",
                    args.idle_minutes)
    threading.Thread(target=announce_when_ready, args=(url,), daemon=True).start()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: supervisor.stop())
    supervisor.run()
    logger.info("Stopped")
    return 0


def _make_log_dir() -> bool:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    return True


if __name__ == "__main__":
    sys.exit(main())

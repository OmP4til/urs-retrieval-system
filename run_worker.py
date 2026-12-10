#!/usr/bin/env python3
"""
Run a background worker.

    python run_worker.py ingest         # reads uploaded .docx and .doc files
    python run_worker.py ocr            # reads uploaded PDFs with the OCR model (slow)
    python run_worker.py match          # matches stored documents against the history
    python run_worker.py maintenance    # requeues jobs whose worker crashed

Start one process per worker you need. ``maintenance`` should always be running:
without it a crashed job stays "running" forever. Each worker loads only what its
jobs need, so start ``ocr`` only if scanned PDFs are expected.

There is no graceful stop on Windows (procrastinate skips signal handling
there), so stopping a worker looks like a crash to the queue. That is safe: the
maintenance worker requeues the interrupted job once its heartbeat is stale.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("worker", choices=sorted(jobs.WORKERS),
                        help="which worker to run: " + ", ".join(
                            f"{name} ({'+'.join(queues)})" for name, (queues, _) in jobs.WORKERS.items()))
    parser.add_argument("--concurrency", type=int, default=None,
                        help="jobs run at once (default: from jobs.WORKERS)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    queues, default_concurrency = jobs.WORKERS[args.worker]
    concurrency = args.concurrency or default_concurrency

    async def run() -> None:
        # The connection pool must be opened before the worker uses it.
        async with jobs.app.open_async():
            await jobs.app.run_worker_async(queues=queues, concurrency=concurrency,
                                            name=f"{args.worker}-worker")

    # Selector loop for the same reason as run_api.py.
    asyncio.run(run(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    main()

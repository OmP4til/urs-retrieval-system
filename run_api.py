#!/usr/bin/env python3
"""
Start the URS Response API.

    python run_api.py

Use this rather than a bare ``uvicorn api.main:create_app``. On Windows the
default asyncio event loop (Proactor) cannot drive async psycopg, so the job
queue's connection pool never connects and startup hangs. This runs uvicorn on
a selector loop, which can.

Listens on API_HOST:API_PORT (127.0.0.1:8000 by default). Set API_HOST=0.0.0.0 to let
other computers on the company network open it.
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn

from config import API_HOST, API_PORT


def main() -> None:
    config = uvicorn.Config("api.main:create_app", factory=True,
                            host=API_HOST, port=API_PORT,
                            loop="none",              # we supply the loop below
                            log_level="info")
    asyncio.run(uvicorn.Server(config).serve(), loop_factory=asyncio.SelectorEventLoop)


if __name__ == "__main__":
    main()

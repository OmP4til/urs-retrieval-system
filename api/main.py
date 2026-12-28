"""
FastAPI application.

Start it with ``python run_api.py``, not a bare ``uvicorn``: on Windows the
default event loop cannot drive async psycopg, and run_api.py supplies one that
can.

The API loads no models. Anything slow is a job: the endpoint enqueues it and a
worker (``python run_worker.py match``) does the work.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware

from api import auth
from api.events import LiveHub, listen_for_saves, saved_event
from api.routes import DOCX_TYPE, router
from api.security import SecurityMiddleware
from utils import jobs
from utils.accounts import AccountError
from utils.responses import NOTIFY_CHANNEL

logger = logging.getLogger(__name__)


class HashedFiles(StaticFiles):
    """
    The build's bundles. Each name contains a hash of its content, so a browser may keep
    one for good: a new build uses new names, and index.html (never cached) points at them.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return response


def mount_frontend(application: FastAPI, directory: Path) -> bool:
    """
    Serve a built single-page app from ``directory``. Returns False if there is none.

    Real files (the hashed bundles, the logo) are served as themselves. Any other
    address - /jobs/15, /documents - is a page the browser router handles, so it
    gets index.html. An unknown /api/... path is still a JSON 404, never a page.
    """
    root = Path(directory).resolve()
    index = root / "index.html"
    if not index.is_file():
        return False

    if (root / "assets").is_dir():
        application.mount("/assets", HashedFiles(directory=root / "assets"), name="assets")

    @application.get("/{path:path}", include_in_schema=False)
    async def single_page_app(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (root / path).resolve()
        if path and root in candidate.parents and candidate.is_file():
            return FileResponse(candidate)
        # The shell must never be cached: it names the current hashed bundles.
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return True


def create_app(services: Optional[jobs.Services] = None,
               serve_frontend: bool = True,
               frontend_dir: Optional[Path] = None) -> FastAPI:
    """
    Build the application.

    Args:
        services: repository and job store. Defaults to the real PostgreSQL ones.
        serve_frontend: also serve the built React app, if it has been built.
        frontend_dir: where that build is; defaults to config.FRONTEND_DIST.

    Jobs are always enqueued on ``jobs.app``. Tests swap its connector for an
    in-memory one with ``jobs.app.replace_connector(...)``.
    """
    queue = jobs.app
    services = services or jobs.services
    hub = LiveHub()

    # How saves reach the browsers watching a document. A database announces them through
    # NOTIFY (listened to below); a test double announces them itself.
    announce = getattr(services.responses, "add_listener", None)
    if announce is not None:
        announce(lambda response: hub.publish(saved_event(response)))

    async def resolve(payload: dict):
        return await asyncio.to_thread(services.responses.get, payload["requirement_id"])

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        listener = None
        if announce is None:
            from utils.db_config import jobs_conninfo
            listener = asyncio.create_task(
                listen_for_saves(jobs_conninfo(), NOTIFY_CHANNEL, resolve, hub))
        try:
            async with queue.open_async():   # the job queue's connection pool
                yield
        finally:
            if listener is not None:
                listener.cancel()
                await asyncio.gather(listener, return_exceptions=True)

    application = FastAPI(title="URS Response API", version="0.1.0", lifespan=lifespan,
                          docs_url=None, redoc_url=None, openapi_url=None)
    application.state.services = services
    application.state.hub = hub
    application.state.queue = queue
    application.add_exception_handler(AccountError, auth.refuse)
    from config import ALLOWED_HOSTS
    # The last one added sees a request first: where it comes from, then who is asking. Answers are
    # compressed on the way out, except live progress (text/event-stream, which must not be held
    # back) and files that are compressed already, which includes Word's.
    application.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=6,
                               exclude_content_types=(*DEFAULT_EXCLUDED_CONTENT_TYPES, DOCX_TYPE))
    application.add_middleware(auth.AuthMiddleware, accounts=services.accounts)
    application.add_middleware(SecurityMiddleware, allowed_hosts=ALLOWED_HOSTS)
    application.include_router(auth.router)
    application.include_router(router)       # before the catch-all, so /api wins
    if serve_frontend:
        from config import FRONTEND_DIST
        mount_frontend(application, frontend_dir or FRONTEND_DIST)
    return application

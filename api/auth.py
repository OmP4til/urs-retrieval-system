"""
Signing in, and keeping everyone else out.

``AuthMiddleware`` refuses every ``/api`` request that does not come from a signed-in person, before
the request's body is read. It lists what is open rather than what is closed, so an endpoint added
later is protected without anyone remembering to do it. It covers WebSockets and event streams too.
The pages themselves (HTML, scripts) hold no data and are served to anyone.

The rules about accounts are in ``utils/accounts.py``.
"""

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse

from api import schemas
from utils.accounts import AccountError, Accounts, User

COOKIE = "urs_session"

# /api/health says only whether the databases answer; run_app.py waits for it at start-up.
OPEN_PATHS = frozenset({"/api/health", "/api/auth/session", "/api/auth/login",
                        "/api/auth/register", "/api/auth/logout"})

router = APIRouter(prefix="/api/auth")


class AuthMiddleware:
    """A plain ASGI middleware, so it covers WebSockets as well as HTTP."""

    def __init__(self, app, accounts: Accounts):
        self.app, self.accounts = app, accounts

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if (scope["type"] not in ("http", "websocket") or path == "/api/health"
                or not (path == "/api" or path.startswith("/api/"))):
            await self.app(scope, receive, send)
            return

        token = HTTPConnection(scope).cookies.get(COOKIE)
        user = await run_in_threadpool(self.accounts.user_for, token) if token else None
        if user is None and path not in OPEN_PATHS:
            if scope["type"] == "websocket":
                await receive()                                # the connect message
                await send({"type": "websocket.close", "code": 1008})
            else:
                await JSONResponse({"detail": "Sign in to continue."}, 401)(scope, receive, send)
            return
        state = {**scope.get("state", {}), "user": user}
        await self.app({**scope, "state": state}, receive, send)


def current_user(connection: HTTPConnection) -> User:
    """The signed-in person. The middleware has already refused anyone else."""
    return connection.state.user


def _accounts(request: Request) -> Accounts:
    return request.app.state.services.accounts


def _computer(request: Request) -> str:
    return request.client.host if request.client else ""


async def _start_session(request: Request, response: Response, user: User) -> dict:
    accounts = _accounts(request)
    token = await run_in_threadpool(accounts.open_session, user)
    response.set_cookie(
        COOKIE, token, max_age=int(accounts.session_lifetime.total_seconds()), httponly=True,
        samesite="lax",
        # Over plain http a secure cookie would never be sent back, so nobody could sign in.
        secure=request.url.scheme == "https")
    return _session(accounts, user)


def _session(accounts: Accounts, user) -> dict:
    return {"user": {"email": user.email, "name": user.name} if user else None,
            "email_domain": accounts.domain}


async def refuse(_request: Request, exc: AccountError) -> JSONResponse:
    """How an ``AccountError`` raised by any endpoint is answered."""
    return JSONResponse({"detail": exc.message}, exc.status)


@router.get("/session", response_model=schemas.Session)
async def session(request: Request):
    """Who is signed in, or ``user: null``."""
    return _session(_accounts(request), request.state.user)


@router.post("/register", response_model=schemas.Session, status_code=201)
async def register(request: Request, response: Response, body: schemas.RegisterBody):
    """Create an account with an address at the company's domain, and sign in."""
    user = await run_in_threadpool(_accounts(request).register, body.email, body.name,
                                   body.password, _computer(request))
    return await _start_session(request, response, user)


@router.post("/login", response_model=schemas.Session)
async def login(request: Request, response: Response, body: schemas.LoginBody):
    user = await run_in_threadpool(_accounts(request).check_password, body.email, body.password,
                                   _computer(request))
    return await _start_session(request, response, user)


@router.post("/logout", status_code=204)
async def logout(request: Request):
    """End this session. Answers the same when there is none."""
    await run_in_threadpool(_accounts(request).close_session, request.cookies.get(COOKIE))
    response = Response(status_code=204)
    response.delete_cookie(COOKIE, httponly=True, samesite="lax")
    return response


@router.post("/password", status_code=204)
async def change_password(request: Request, body: schemas.PasswordBody):
    """Change your own password. Every other place you are signed in is signed out."""
    await run_in_threadpool(_accounts(request).change_password, current_user(request),
                            body.current_password, body.new_password,
                            request.cookies[COOKIE], _computer(request))
    return Response(status_code=204)

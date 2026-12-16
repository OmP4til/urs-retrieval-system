"""
Protection against other websites, and safer defaults for the pages.

There is no login, so the only thing keeping a stranger's web page from using this app is
the browser's own rules, and those leave two gaps:

* A page on any site can submit a plain form (multipart upload, or a POST with no body) to
  ``http://localhost:8000``, and the browser sends it. That is enough to upload files or queue
  matches. A JSON request needs permission first, but these do not.
* A page on any site can open a WebSocket to the app and read what comes through it.

Both carry an ``Origin`` header naming the page that started them. A page served by this app
has the same origin as the address it was loaded from, so a request whose Origin differs from
its Host is somebody else's page, and is refused. Requests with no Origin (curl, the workers,
tests) are not browsers acting for a stranger and pass.

That comparison is not enough by itself. A stranger can point their own domain name at
127.0.0.1 ("DNS rebinding"), after which their page's Origin and Host agree and the browser
lets it read every answer. So a request must also be addressed to a name this computer is
known by: ``localhost``, its own machine name, a plain IP address (which nobody can
re-point), or a name listed in ``URS_ALLOWED_HOSTS``.

The headers keep a browser from guessing at types, from putting the app in a frame, and from
loading anything the app did not ship.
"""

import ipaddress
import json
import socket
from typing import Iterable
from urllib.parse import urlsplit

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

SECURITY_HEADERS = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
    (b"content-security-policy", (
        b"default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        # A PDF chosen on the upload page is shown in the browser's viewer from a blob: address the
        # page made itself from the user's own file. Nothing else may be framed.
        b"frame-src blob:; "
        b"frame-ancestors 'none'; base-uri 'self'; form-action 'self'")),
)


def _header(scope: dict, name: bytes) -> str:
    for key, value in scope.get("headers", ()):
        if key == name:
            return value.decode("latin-1")
    return ""


def is_cross_origin(scope: dict) -> bool:
    """True when the request names an Origin other than the address it was sent to."""
    origin = _header(scope, b"origin")
    if not origin:
        return False
    host = _header(scope, b"host")
    # A browser sends the literal string "null" for a sandboxed or file page: not ours either.
    return urlsplit(origin).netloc.lower() != host.lower()


def is_known_host(scope: dict, names: frozenset) -> bool:
    """True when the request is addressed to this computer by a name nobody else controls."""
    try:
        name = urlsplit("//" + _header(scope, b"host")).hostname
    except ValueError:
        return False
    if not name:
        return False
    if name in names:
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


async def _refuse(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    await send({"type": "http.response.start", "status": status, "headers": [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()), *SECURITY_HEADERS]})
    await send({"type": "http.response.body", "body": body})


class SecurityMiddleware:
    """A plain ASGI middleware, so it covers WebSockets as well as HTTP."""

    def __init__(self, app, allowed_hosts: Iterable[str] = ()):
        self.app = app
        self.names = frozenset(
            name.strip().lower()
            for name in ("localhost", socket.gethostname(), *allowed_hosts) if name.strip())

    async def __call__(self, scope, receive, send):
        kind = scope["type"]

        if kind == "websocket" and (
                not is_known_host(scope, self.names) or is_cross_origin(scope)):
            await receive()                                    # the connect message
            await send({"type": "websocket.close", "code": 1008})
            return

        if kind == "http":
            if not is_known_host(scope, self.names):          # reading is refused too
                await _refuse(send, 400, "This app does not answer to that host name. "
                                         "Add it to URS_ALLOWED_HOSTS to use it.")
                return
            if scope["method"] not in SAFE_METHODS and is_cross_origin(scope):
                await _refuse(send, 403, "Cross-site requests are not allowed.")
                return

            async def send_with_headers(message):
                if message["type"] == "http.response.start":
                    present = {key.lower() for key, _ in message.get("headers", ())}
                    message = {**message, "headers": [
                        *message.get("headers", ()),
                        *(pair for pair in SECURITY_HEADERS if pair[0] not in present)]}
                await send(message)

            await self.app(scope, receive, send_with_headers)
            return

        await self.app(scope, receive, send)

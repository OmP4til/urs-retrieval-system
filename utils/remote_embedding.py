"""
A client for ``run_embedding_server.py``: embeddings made on another computer.

Light on purpose (standard library and numpy), so the API process may import it: it loads
no model. Nothing in the app uses it yet; ``scripts/diagnose_embedding_models.py`` does, to
compare the model on that computer with the one the app uses.

The server's address and token come from the environment, never from the repository:

    EMBEDDING_SERVER_URL    e.g. http://192.168.1.20:8001
    EMBEDDING_SERVER_TOKEN  the same token the server was started with

Requirement text is sent to that computer. Only point this at one the owner of the data
has approved.
"""

import json
import os
import time
import urllib.error
import urllib.request
from typing import List, Optional, Sequence
from urllib.parse import urlparse

import numpy as np

CHUNK = 64              # texts per request
RETRIES = 2             # extra tries when the server cannot be reached; never for a refusal


class RemoteEmbeddingError(RuntimeError):
    """The server could not be reached, refused the request, or answered nonsense."""


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """
    Never follow a redirect. urllib would carry the Authorization header to wherever the
    redirect points, which could hand the token to another server, and the embedding server
    never redirects, so a redirect means something else is on that address.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_opener = urllib.request.build_opener(_NoRedirects)

class RemoteEmbeddingClient:
    def __init__(self, url: str, token: str, timeout: float = 300.0, chunk: int = CHUNK):
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise RemoteEmbeddingError(f"EMBEDDING_SERVER_URL must look like http://host:port, not {url!r}")
        if not token:
            raise RemoteEmbeddingError("A token is required (EMBEDDING_SERVER_TOKEN).")
        self.url = url.rstrip("/")
        self._token = token
        self.timeout = timeout
        self.chunk = chunk
        self.model_name: Optional[str] = None

    @classmethod
    def from_environment(cls) -> "RemoteEmbeddingClient":
        url, token = os.getenv("EMBEDDING_SERVER_URL", ""), os.getenv("EMBEDDING_SERVER_TOKEN", "")
        if not url or not token:
            raise RemoteEmbeddingError("Set EMBEDDING_SERVER_URL and EMBEDDING_SERVER_TOKEN "
                                       "(in .env or the environment) to use the remote embedding server.")
        return cls(url, token)

    # ----------------------------------------------------------------------- #
    def _request(self, path: str, payload: Optional[dict] = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if payload is not None:
            headers["Authorization"] = f"Bearer {self._token}"
        last: Optional[Exception] = None
        for attempt in range(RETRIES + 1):
            request = urllib.request.Request(self.url + path, data=data, headers=headers,
                                             method="POST" if payload is not None else "GET")
            try:
                with _opener.open(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8", errors="replace")
                try:
                    return json.loads(body)
                except ValueError:
                    raise RemoteEmbeddingError(
                        f"{self.url}{path} did not answer with JSON, so it is probably not the "
                        f"embedding server.") from None
            except urllib.error.HTTPError as exc:                 # the server answered: do not retry
                if exc.code == 401:
                    raise RemoteEmbeddingError("The embedding server refused the token.") from None
                if 300 <= exc.code < 400:
                    raise RemoteEmbeddingError(
                        f"{self.url}{path} redirected to {exc.headers.get('Location', 'somewhere else')}. "
                        f"The embedding server never redirects, so another program is using that "
                        f"address and port.") from None
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                raise RemoteEmbeddingError(f"The embedding server answered {exc.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise RemoteEmbeddingError(f"Cannot reach the embedding server at {self.url}: {last}")

    def health(self) -> dict:
        """What the server is running. Needs no token, sends no text."""
        info = self._request("/health")
        self.model_name = info.get("model")
        return info

    def encode(self, texts: Sequence[str], prompt: str = "", dimensions: Optional[int] = None) -> np.ndarray:
        """Unit-length vectors, one row per text, in the order given."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        rows: List[List[float]] = []
        for start in range(0, len(texts), self.chunk):
            body = {"texts": list(texts[start:start + self.chunk]), "prompt": prompt}
            if dimensions is not None:
                body["dimensions"] = dimensions
            answer = self._request("/embed", body)
            self.model_name = answer.get("model", self.model_name)
            rows.extend(answer["embeddings"])
        if len(rows) != len(texts):
            raise RemoteEmbeddingError(f"Sent {len(texts)} texts and got {len(rows)} vectors back.")
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), -1)

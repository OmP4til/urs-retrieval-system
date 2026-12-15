"""
Tests for run_embedding_server.py and utils/remote_embedding.py.

The server runs for real, on a free local port, with a stand-in for the model: only the
weights are faked. The client talks to it over a real socket.

    python tests/test_embedding_server.py
"""

import hashlib
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import uvicorn

import run_embedding_server as server
from utils import remote_embedding
from utils.remote_embedding import RemoteEmbeddingClient, RemoteEmbeddingError

TOKEN = "a-long-enough-test-token"
DIMENSIONS = 64


def fake_vector(text: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    vector = np.random.default_rng(seed).normal(size=DIMENSIONS).astype(np.float32)
    return vector / np.linalg.norm(vector)


class Running:
    """The real app on a free port, in a thread. ``seen`` records what the model was asked to embed."""

    def __init__(self, token=TOKEN):
        self.seen = []
        self.batch_sizes = []

        def encode(texts, batch_size):
            self.seen.extend(texts)
            self.batch_sizes.append(batch_size)
            return np.vstack([fake_vector(t) for t in texts])

        app = server.create_app(encode, "fake/model", DIMENSIONS, "cpu", token)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("the test server did not start")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=5)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def client(self, token=TOKEN, **kwargs):
        return RemoteEmbeddingClient(self.url, token, timeout=10, **kwargs)


def post(running, body, token=TOKEN):
    import json
    import urllib.error
    import urllib.request
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(running.url + "/embed", data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


# --------------------------------------------------------------------------- #
# The server
# --------------------------------------------------------------------------- #
def test_health_needs_no_token_and_names_the_model():
    with Running() as running:
        info = running.client().health()
    assert info == {"status": "ok", "model": "fake/model", "device": "cpu", "dimensions": DIMENSIONS}


def test_embedding_needs_the_right_token():
    with Running() as running:
        assert post(running, {"texts": ["a"]}, token=None)[0] == 401
        assert post(running, {"texts": ["a"]}, token="the-wrong-token-entirely")[0] == 401
        assert post(running, {"texts": ["a"]}, token=TOKEN[:-1])[0] == 401
        assert post(running, {"texts": ["a"]})[0] == 200
        assert running.seen == ["a"]               # the refused requests never reached the model


def test_it_refuses_to_start_with_a_short_token():
    try:
        server.create_app(lambda t, b: None, "m", DIMENSIONS, "cpu", "short")
    except ValueError as exc:
        assert "at least" in str(exc)
    else:
        raise AssertionError("a short token was accepted")


def test_vectors_come_back_in_order_and_unit_length():
    with Running() as running:
        status, answer = post(running, {"texts": ["first", "second", "third"]})
    assert status == 200 and answer["model"] == "fake/model" and answer["dimensions"] == DIMENSIONS
    vectors = np.array(answer["embeddings"])
    for row, text in zip(vectors, ["first", "second", "third"]):
        assert np.allclose(row, fake_vector(text), atol=1e-5)
        assert abs(np.linalg.norm(row) - 1) < 1e-4


def test_the_prompt_goes_in_front_of_every_text_and_nothing_else_changes():
    with Running() as running:
        post(running, {"texts": ["one", "two"], "prompt": "Instruct: match\nQuery:"})
        assert running.seen == ["Instruct: match\nQuery:one", "Instruct: match\nQuery:two"]


def test_fewer_dimensions_keep_the_first_numbers_and_renormalise():
    with Running() as running:
        _, answer = post(running, {"texts": ["x"], "dimensions": 40})
    row = np.array(answer["embeddings"][0])
    expected = fake_vector("x")[:40]
    expected = expected / np.linalg.norm(expected)
    assert answer["dimensions"] == 40 and np.allclose(row, expected, atol=1e-5)


def test_bad_requests_are_refused_before_the_model_sees_them():
    with Running() as running:
        assert post(running, {"texts": []})[0] == 422
        assert post(running, {"texts": ["x"] * (server.MAX_TEXTS + 1)})[0] == 422
        assert post(running, {"texts": ["x"], "dimensions": DIMENSIONS + 1})[0] == 422
        assert post(running, {"texts": ["x"], "dimensions": server.MIN_DIMENSIONS - 1})[0] == 422
        assert post(running, {"texts": ["x" * (server.MAX_CHARS + 1)]})[0] == 413
        assert post(running, {"texts": [1, 2]})[0] == 422
        assert running.seen == []


def test_the_text_of_a_request_is_never_logged():
    secret = "the confidential requirement text 9f3a"
    records = []

    class Catch(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    handler = Catch(level=logging.DEBUG)
    root = logging.getLogger()
    previous = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    try:
        with Running() as running:
            post(running, {"texts": [secret]})
    finally:
        root.removeHandler(handler)
        root.setLevel(previous)
    assert not any(secret in message for message in records)


def test_the_server_module_does_not_import_the_model_stack():
    code = ("import sys; import run_embedding_server; "
            "heavy = [m for m in ('torch', 'sentence_transformers', 'transformers') if m in sys.modules]; "
            "print(','.join(heavy)); sys.exit(1 if heavy else 0)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert result.returncode == 0, f"importing the server loaded: {result.stdout.strip() or result.stderr[-300:]}"


def test_it_will_not_start_without_a_token():
    env = {k: v for k, v in os.environ.items() if k != "EMBEDDING_SERVER_TOKEN"}
    result = subprocess.run([sys.executable, str(ROOT / "run_embedding_server.py")], capture_output=True,
                            text=True, cwd=str(ROOT), env=env, timeout=60)
    assert result.returncode != 0 and "EMBEDDING_SERVER_TOKEN" in (result.stdout + result.stderr)


# --------------------------------------------------------------------------- #
# The client
# --------------------------------------------------------------------------- #
def test_the_client_splits_a_long_list_and_keeps_the_order():
    texts = [f"requirement number {i}" for i in range(150)]
    with Running() as running:
        vectors = running.client(chunk=64).encode(texts)
        assert running.seen == texts
    assert vectors.shape == (150, DIMENSIONS) and vectors.dtype == np.float32
    assert np.allclose(vectors[149], fake_vector(texts[149]), atol=1e-5)


def test_the_client_passes_the_prompt_and_dimensions_on():
    with Running() as running:
        vectors = running.client().encode(["a", "b"], prompt="P:", dimensions=40)
        assert running.seen == ["P:a", "P:b"]
    assert vectors.shape == (2, 40)


def test_encoding_nothing_sends_nothing():
    with Running() as running:
        assert running.client().encode([]).shape[0] == 0
        assert running.seen == []


def test_a_wrong_token_is_a_clear_error_and_never_prints_the_token():
    with Running() as running:
        try:
            running.client(token="not-the-right-token-at-all").encode(["a"])
        except RemoteEmbeddingError as exc:
            assert "refused the token" in str(exc) and "not-the-right-token" not in str(exc)
        else:
            raise AssertionError("a wrong token was accepted")


def test_an_unreachable_server_is_a_clear_error(monkeypatch=None):
    with socket.socket() as probe:                     # a port nobody listens on
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    original = remote_embedding.time.sleep
    remote_embedding.time.sleep = lambda seconds: None
    try:
        try:
            RemoteEmbeddingClient(f"http://127.0.0.1:{port}", TOKEN, timeout=2).encode(["a"])
        except RemoteEmbeddingError as exc:
            assert "Cannot reach" in str(exc)
        else:
            raise AssertionError("an unreachable server did not raise")
    finally:
        remote_embedding.time.sleep = original


def test_a_refusal_is_not_retried():
    with Running() as running:
        calls = []
        client = running.client()
        original = client._request

        def counting(path, payload=None):
            calls.append(path)
            return original(path, payload)

        client._request = counting
        try:
            client.encode(["x" * (server.MAX_CHARS + 1)])
        except RemoteEmbeddingError as exc:
            assert "413" in str(exc)
        assert calls == ["/embed"]


class Stub:
    """A web server that is not the embedding server. ``answer(handler)`` replies; ``requests`` records them."""

    def __init__(self, answer):
        import http.server
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    self.rfile.read(length)
                outer.requests.append((self.command, self.path, self.headers.get("Authorization")))
                answer(self)

            do_GET = do_POST = _handle

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def redirect_to(location):
    def answer(handler):
        handler.send_response(303)
        handler.send_header("Location", location)
        handler.send_header("Content-Length", "0")
        handler.end_headers()
    return answer


def test_a_redirect_is_an_error_and_the_token_never_follows_it():
    """Another program on the port that redirects to a login page, and a redirect to another host."""
    with Stub(lambda h: (h.send_response(200), h.send_header("Content-Length", "0"), h.end_headers())) as elsewhere:
        with Stub(redirect_to(elsewhere.url + "/collect")) as other:
            client = RemoteEmbeddingClient(other.url, TOKEN, timeout=5)
            for call in (client.health, lambda: client.encode(["secret text"])):
                try:
                    call()
                except RemoteEmbeddingError as exc:
                    assert "redirected" in str(exc) and "another program" in str(exc) and TOKEN not in str(exc)
                else:
                    raise AssertionError("a redirect was followed")
            assert len(other.requests) == 2          # one try each, no retries
            assert elsewhere.requests == []          # the token was not carried to the other server


def test_an_answer_that_is_not_json_is_a_clear_error():
    def page(handler):
        body = b"<html>Please log in</html>"
        handler.send_response(200)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    with Stub(page) as stub:
        try:
            RemoteEmbeddingClient(stub.url, TOKEN, timeout=5).health()
        except RemoteEmbeddingError as exc:
            assert "not the embedding server" in str(exc)
        else:
            raise AssertionError("an HTML page was accepted")


def test_the_client_wants_an_address_and_a_token():
    for url, token in [("", TOKEN), ("192.168.1.2:8001", TOKEN), ("ftp://host", TOKEN), ("http://host:1", "")]:
        try:
            RemoteEmbeddingClient(url, token)
        except RemoteEmbeddingError:
            continue
        raise AssertionError(f"accepted {url!r} / {token!r}")
    saved = {k: os.environ.pop(k, None) for k in ("EMBEDDING_SERVER_URL", "EMBEDDING_SERVER_TOKEN")}
    try:
        try:
            RemoteEmbeddingClient.from_environment()
        except RemoteEmbeddingError as exc:
            assert "EMBEDDING_SERVER_URL" in str(exc)
        else:
            raise AssertionError("from_environment worked with nothing set")
        os.environ.update(EMBEDDING_SERVER_URL="http://host:1/", EMBEDDING_SERVER_TOKEN=TOKEN)
        assert RemoteEmbeddingClient.from_environment().url == "http://host:1"
    finally:
        for key in ("EMBEDDING_SERVER_URL", "EMBEDDING_SERVER_TOKEN"):
            os.environ.pop(key, None)
        os.environ.update({k: v for k, v in saved.items() if v is not None})


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)

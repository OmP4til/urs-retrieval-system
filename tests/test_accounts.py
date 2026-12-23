"""
Tests for signing in: the account rules (utils/accounts.py), the password hashing, the limit on
guesses, the endpoints and the middleware that keeps everyone else out (api/auth.py). No database:
the in-memory store stands in.

    python tests/test_accounts.py
"""

import io
import os
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

os.environ.setdefault("POSTGRES_PASSWORD", "unused-in-tests")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import api.routes as routes
import manage_users
from api.auth import COOKIE, OPEN_PATHS
from test_api import client_for, sign_in
from utils import accounts as accounts_module
from utils.accounts import (GUESS_LIMIT, AccountError, Accounts, InMemoryAccountStore, check_email,
                            check_name)
from utils.passwords import hash_password, verify_password
from utils.throttle import Throttle

PASSWORD = "made-up for tests 1"
OTHER_PASSWORD = "made-up for tests 2"
ASHA = {"email": "asha.patel@glatt.com", "name": "Asha Patel", "password": PASSWORD}


def new_accounts(**options):
    return Accounts(InMemoryAccountStore(), domain="glatt.com", **options)


def refused(work, status=None):
    """The message of the AccountError that ``work`` must raise."""
    try:
        work()
    except AccountError as exc:
        assert status is None or exc.status == status, (exc.status, exc.message)
        return exc.message
    raise AssertionError("expected it to be refused")


def register(client, **changes):
    return client.post("/api/auth/register", json={**ASHA, **changes})


def login(client, email=ASHA["email"], password=PASSWORD):
    return client.post("/api/auth/login", json={"email": email, "password": password})


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #
def test_only_plain_addresses_at_the_company_domain_are_accepted():
    assert check_email("  Asha.Patel@GLATT.com ", "glatt.com") == "asha.patel@glatt.com"
    assert check_email("p.o'neil-smith_2@glatt.com", "glatt.com") == "p.o'neil-smith_2@glatt.com"
    for wrong in ("asha@gmail.com", "asha@notglatt.com", "asha@glatt.com.evil.com", "asha@glatt.co",
                  "@glatt.com", "glatt.com", "", "asha@evil.com@glatt.com", "asha@sub.glatt.com",
                  "asha patel@glatt.com", "asha@glattXcom", "asha@glatt.com\nx", "a" * 300 + "@glatt.com",
                  "asha\x00@glatt.com", ".asha@glatt.com"):
        assert "@glatt.com" in refused(lambda: check_email(wrong, "glatt.com")), wrong


def test_a_name_is_tidied_and_must_be_one():
    assert check_name("  Asha\t  Patel ") == "Asha Patel"
    assert check_name("Asha\u200b Patel\x00") == "Asha Patel"            # invisible characters
    for wrong in ("", "   ", "...", "123", "a" * 101):
        refused(lambda: check_name(wrong))


def test_weak_passwords_are_refused():
    for weak in ("short", "aaaaaaaaaaaa", "asha.patel@glatt.com", "ASHA.PATEL", "x" * 201):
        refused(lambda: new_accounts().register(ASHA["email"], "Asha", weak))


def test_two_accounts_cannot_share_an_address_or_look_alike_names():
    accounts = new_accounts()
    accounts.register(**ASHA)
    assert "already an account" in refused(
        lambda: accounts.register("ASHA.PATEL@glatt.com", "Someone", PASSWORD), 409)
    for name in ("asha  PATEL", "Asha\u200b Patel", "\uff21sha Patel"):
        assert "that name" in refused(
            lambda: accounts.register("other@glatt.com", name, PASSWORD), 409), name


# --------------------------------------------------------------------------- #
# Passwords, guesses and sessions
# --------------------------------------------------------------------------- #
def test_a_password_is_stored_as_a_salted_hash():
    first, second = hash_password(PASSWORD), hash_password(PASSWORD)
    assert first != second and PASSWORD not in first
    assert verify_password(PASSWORD, first) and not verify_password(OTHER_PASSWORD, first)
    assert not verify_password(PASSWORD, "nonsense") and not verify_password(PASSWORD, "")


def test_a_wrong_password_and_an_unknown_address_look_the_same():
    accounts = new_accounts()
    accounts.register(**ASHA)
    wrong = refused(lambda: accounts.check_password(ASHA["email"], OTHER_PASSWORD), 401)
    unknown = refused(lambda: accounts.check_password("nobody@glatt.com", PASSWORD), 401)
    assert wrong == unknown


def test_an_unknown_address_costs_as_much_work_as_a_wrong_password():
    hashed = []
    original = accounts_module.pretend_to_verify
    accounts_module.pretend_to_verify = hashed.append
    try:
        refused(lambda: new_accounts().check_password("nobody@glatt.com", PASSWORD), 401)
    finally:
        accounts_module.pretend_to_verify = original
    assert hashed == [PASSWORD]


def test_guessing_is_stopped_even_with_the_right_password_and_only_for_that_computer():
    accounts = new_accounts()
    accounts.register(**ASHA)
    original = accounts_module.verify_password
    accounts_module.verify_password = lambda password, stored: password == PASSWORD       # quick
    try:
        for _ in range(GUESS_LIMIT):
            refused(lambda: accounts.check_password(ASHA["email"], "wrong", "10.0.0.5"), 401)
        message = refused(lambda: accounts.check_password(ASHA["email"], PASSWORD, "10.0.0.5"), 429)
        assert "Try again in" in message
        # Someone else guessing must not be able to lock her out of her own computer.
        assert accounts.check_password(ASHA["email"], PASSWORD, "10.0.0.6").name == "Asha Patel"
    finally:
        accounts_module.verify_password = original


def test_the_throttle_lets_go_after_its_window_and_forgets_old_keys():
    now = [0.0]
    throttle = Throttle(2, 60, clock=lambda: now[0])
    assert throttle.attempt("a") == 0 and throttle.attempt("a") == 0
    assert throttle.attempt("a") == 60 and throttle.attempt("b") == 0
    now[0] = 61
    assert throttle.attempt("a") == 0
    now[0] = 500
    for n in range(1100):
        throttle.attempt(n)
    assert "a" not in throttle._attempts and "b" not in throttle._attempts


def test_a_session_works_until_it_expires_and_its_token_is_not_stored():
    accounts = new_accounts()
    user = accounts.register(**ASHA)
    token = accounts.open_session(user)
    assert accounts.user_for(token) == user
    assert token not in str(accounts.store._sessions)
    for wrong in (None, "", "guess", token + "x"):
        assert accounts.user_for(wrong) is None

    expired = Accounts(accounts.store, domain="glatt.com", session_days=-1)
    assert expired.user_for(expired.open_session(user)) is None


def test_switching_an_account_off_ends_its_sessions_and_stops_sign_in():
    accounts = new_accounts()
    token = accounts.open_session(accounts.register(**ASHA))
    accounts.set_disabled("Asha.Patel@glatt.com", True)
    assert accounts.user_for(token) is None
    assert "switched off" in refused(lambda: accounts.check_password(ASHA["email"], PASSWORD), 403)
    accounts.set_disabled(ASHA["email"], False)
    assert accounts.user_for(token) is None                       # a new sign-in is needed
    assert accounts.check_password(ASHA["email"], PASSWORD)


# --------------------------------------------------------------------------- #
# The endpoints
# --------------------------------------------------------------------------- #
def test_registering_signs_in_and_the_cookie_cannot_be_read_by_scripts():
    with client_for(signed_in=False) as (client, _):
        assert client.get("/api/auth/session").json() == {"user": None, "email_domain": "glatt.com"}
        response = register(client)
        cookie = response.headers["set-cookie"]
        me = client.get("/api/auth/session").json()
        documents = client.get("/api/documents")
    assert response.status_code == 201
    assert response.json()["user"] == {"email": ASHA["email"], "name": "Asha Patel"} == me["user"]
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie and "Secure" not in cookie
    assert PASSWORD not in response.text and documents.status_code == 200


def test_the_cookie_is_marked_secure_over_https():
    with client_for(signed_in=False) as (client, _):
        client.base_url = "https://testserver"
        assert "Secure" in register(client).headers["set-cookie"]


def test_signing_out_ends_the_session_itself_not_only_the_cookie():
    with client_for(signed_in=False) as (client, _):
        register(client)
        token = client.cookies[COOKIE]
        assert client.post("/api/auth/logout").status_code == 204
        assert COOKIE not in client.cookies
        client.cookies.set(COOKIE, token)                         # a copy of the old cookie
        assert client.get("/api/documents").status_code == 401
        client.cookies.clear()
        assert client.post("/api/auth/logout").status_code == 204       # nothing to end


def test_signing_in_and_being_refused():
    with client_for(signed_in=False) as (client, _):
        register(client)
        client.cookies.clear()
        wrong = login(client, password=OTHER_PASSWORD)
        assert wrong.status_code == 401 and "wrong" in wrong.json()["detail"]
        assert client.get("/api/documents").status_code == 401
        assert login(client, email=" Asha.Patel@GLATT.com ").status_code == 200
        assert client.get("/api/documents").status_code == 200


def test_registering_with_another_domain_is_refused_by_the_server():
    with client_for(signed_in=False) as (client, services):
        response = register(client, email="asha@gmail.com")
        assert response.status_code == 400 and "@glatt.com" in response.json()["detail"]
        assert services.accounts.store.all() == [] and COOKIE not in client.cookies


def test_changing_the_password_signs_out_everywhere_else():
    with client_for(signed_in=False) as (client, services):
        register(client)
        user = services.accounts.store.find(ASHA["email"]).user
        elsewhere = services.accounts.open_session(user)

        def change(current, new):
            return client.post("/api/auth/password",
                               json={"current_password": current, "new_password": new})

        wrong = change(OTHER_PASSWORD, "another made-up one")
        assert wrong.status_code == 400 and "current password" in wrong.json()["detail"]
        assert change(PASSWORD, "short").status_code == 400
        assert services.accounts.user_for(elsewhere) is not None

        assert change(PASSWORD, OTHER_PASSWORD).status_code == 204
        assert client.get("/api/documents").status_code == 200    # still signed in here
        assert services.accounts.user_for(elsewhere) is None
        assert login(client, password=PASSWORD).status_code == 401
        assert login(client, password=OTHER_PASSWORD).status_code == 200


# --------------------------------------------------------------------------- #
# Everyone else is kept out
# --------------------------------------------------------------------------- #
def _api_routes(routes_, found):
    for route in routes_:
        inner = getattr(route, "routes", None) or getattr(
            getattr(route, "original_router", None), "routes", None)
        if inner:
            _api_routes(inner, found)
        elif getattr(route, "path", "").startswith("/api"):
            found.append((route.path, sorted(getattr(route, "methods", None) or ["WEBSOCKET"])))
    return found


def test_every_endpoint_but_the_open_ones_needs_a_signed_in_person():
    with client_for(signed_in=False) as (client, _):
        checked = 0
        for path, methods in _api_routes(client.app.routes, []):
            if path in OPEN_PATHS or methods == ["WEBSOCKET"]:
                continue
            address = re.sub(r"\{[^}]+\}", "7", path)
            for method in methods:
                response = client.request(method, address)
                assert response.status_code == 401, f"{method} {address}: {response.status_code}"
                checked += 1
        assert checked >= 15, f"only {checked} endpoints were found"
        assert client.get("/api/not-there").status_code == 401    # nor say what exists
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(path).status_code == 404


def test_a_document_cannot_be_watched_live_without_signing_in():
    with client_for(signed_in=False) as (client, _):
        try:
            with client.websocket_connect("/api/documents/7/live"):
                raise AssertionError("expected the connection to be refused")
        except WebSocketDisconnect as exc:
            assert exc.code == 1008


def test_a_live_connection_closes_when_the_session_ends():
    original, routes.SESSION_CHECK_SECONDS = routes.SESSION_CHECK_SECONDS, 0.02
    try:
        with client_for() as (client, services):
            with client.websocket_connect("/api/documents/7/live") as socket:
                services.accounts.set_disabled("asha@glatt.com", True)
                try:
                    socket.receive_json()
                    raise AssertionError("expected the connection to be closed")
                except WebSocketDisconnect as exc:
                    assert exc.code == 1008
    finally:
        routes.SESSION_CHECK_SECONDS = original


def test_a_body_too_large_is_refused_before_it_is_read():
    with client_for(signed_in=False) as (client, _):
        huge = client.post("/api/auth/login", content=b"x" * 70_000,
                           headers={"Content-Type": "application/json"})
        unsized = client.post("/api/auth/login", content=iter([b"{}"]))
    assert huge.status_code == 413 and unsized.status_code == 411


# --------------------------------------------------------------------------- #
# manage_users.py
# --------------------------------------------------------------------------- #
def test_the_command_line_tool_lists_resets_and_switches_off():
    accounts = new_accounts()
    token = accounts.open_session(accounts.register(**ASHA))
    original, manage_users.Accounts = manage_users.Accounts, lambda: accounts

    def run(*args):
        out = io.StringIO()
        with redirect_stdout(out):
            code = manage_users.main(list(args))
        return code, out.getvalue()

    try:
        code, listed = run("list")
        assert code == 0 and "asha.patel@glatt.com" in listed and "active" in listed

        code, said = run("reset-password", ASHA["email"])
        new = re.search(r": (\S+)\n", said).group(1)
        assert code == 0 and accounts.user_for(token) is None
        refused(lambda: accounts.check_password(ASHA["email"], PASSWORD), 401)
        assert accounts.check_password(ASHA["email"], new)

        assert run("disable", ASHA["email"])[0] == 0 and "switched off" in run("list")[1]
        assert run("enable", ASHA["email"])[0] == 0 and "switched off" not in run("list")[1]
        assert run("disable", "nobody@glatt.com")[0] == 1
    finally:
        manage_users.Accounts = original


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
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

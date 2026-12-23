"""
Storing passwords so that a stolen database does not give them away.

Each password is hashed with scrypt (in Python's standard library) and its own random salt. scrypt
is slow and needs 32 MB on purpose: guessing has to pay that price for every guess. The settings
are kept with each hash, so they can be raised later without breaking the passwords already stored.
"""

import base64
import hashlib
import hmac
import secrets
import threading

_N, _R, _P = 2 ** 15, 8, 3
_SALT_BYTES, _KEY_BYTES = 16, 32
_MAX_MEMORY = 128 * 1024 * 1024

# Hashing is the one costly thing a stranger can ask for, so only a few run at a time.
_SLOTS = threading.BoundedSemaphore(4)


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    with _SLOTS:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p,
                              maxmem=_MAX_MEMORY, dklen=_KEY_BYTES)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(_SALT_BYTES)
    key = _scrypt(password, salt, _N, _R, _P)
    return "$".join(("scrypt", str(_N), str(_R), str(_P),
                     base64.b64encode(salt).decode(), base64.b64encode(key).decode()))


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, key = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(key)
        actual = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)


# Checked when there is no such account, so that answer takes as long as a wrong password does.
_NOBODY = "$".join(("scrypt", str(_N), str(_R), str(_P),
                    base64.b64encode(bytes(_SALT_BYTES)).decode(),
                    base64.b64encode(bytes(_KEY_BYTES)).decode()))


def pretend_to_verify(password: str) -> None:
    verify_password(password, _NOBODY)

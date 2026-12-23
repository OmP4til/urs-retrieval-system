"""
A limit on how often something may be tried, kept in memory.

Used to stop password guessing. The counts belong to one API process and start again when it does.
"""

import threading
import time
from typing import Callable, Dict, Hashable, List


class Throttle:
    """At most ``limit`` attempts for each key in any ``window`` seconds."""

    def __init__(self, limit: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window, self._clock = limit, window, clock
        self._attempts: Dict[Hashable, List[float]] = {}
        self._lock = threading.Lock()

    def attempt(self, key: Hashable) -> float:
        """
        Count an attempt. Returns 0 if it may go ahead, otherwise the seconds until the next one may.

        Counted before the outcome is known, so many guesses sent at once cannot slip through.
        """
        now = self._clock()
        with self._lock:
            if len(self._attempts) > 1000:                   # forget keys nobody has used lately
                self._attempts = {k: times for k, times in self._attempts.items()
                                  if now - times[-1] < self.window}
            recent = [at for at in self._attempts.get(key, ()) if now - at < self.window]
            if len(recent) >= self.limit:
                self._attempts[key] = recent
                return self.window - (now - recent[0])
            self._attempts[key] = [*recent, now]
            return 0.0

    def clear(self, key: Hashable) -> None:
        with self._lock:
            self._attempts.pop(key, None)

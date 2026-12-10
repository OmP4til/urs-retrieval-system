"""
Live updates: telling browsers that a response changed.

Two pieces:

``LiveHub``  an in-process fan-out. WebSocket handlers subscribe to a document; anything
             that publishes an event reaches every subscriber of that document.

``listen_for_saves``  a background task that LISTENs on PostgreSQL's ``response_saved``
             channel and publishes what it hears into the hub. Because the notification
             comes from the database, a save made through *any* API process reaches the
             browsers connected to *every* API process, with no Redis.

Slow clients cannot hold the server up: each subscriber has a bounded queue, and one
that falls too far behind is disconnected (it reconnects and refetches).
"""

import asyncio
import json
import logging
import threading
from typing import Any, Awaitable, Callable, Dict, Optional, Set

logger = logging.getLogger(__name__)

# A reviewer typing is a handful of events a second at most. A client more than this far
# behind has stopped reading.
MAX_QUEUED_EVENTS = 200

Event = Dict[str, Any]


class Subscription:
    """One connected browser's view of one document."""

    def __init__(self, document_id: int, loop: asyncio.AbstractEventLoop):
        self.document_id = document_id
        self.loop = loop
        self.queue: "asyncio.Queue[Event]" = asyncio.Queue(maxsize=MAX_QUEUED_EVENTS)
        self.overflowed = False

    def offer(self, event: Event) -> None:
        """Runs on the subscriber's own loop."""
        try:
            self.queue.put_nowait(event)
        except asyncio.QueueFull:
            self.overflowed = True


class LiveHub:
    """Subscribers by document. ``publish`` is safe to call from any thread."""

    def __init__(self) -> None:
        self._subscribers: Dict[int, Set[Subscription]] = {}
        self._lock = threading.Lock()

    def subscribe(self, document_id: int) -> Subscription:
        """Must be called from the event loop that will read the subscription."""
        subscription = Subscription(document_id, asyncio.get_running_loop())
        with self._lock:
            self._subscribers.setdefault(document_id, set()).add(subscription)
        return subscription

    def unsubscribe(self, subscription: Subscription) -> None:
        with self._lock:
            group = self._subscribers.get(subscription.document_id)
            if group is not None:
                group.discard(subscription)
                if not group:
                    del self._subscribers[subscription.document_id]

    def subscriber_count(self, document_id: Optional[int] = None) -> int:
        with self._lock:
            if document_id is not None:
                return len(self._subscribers.get(document_id, ()))
            return sum(len(group) for group in self._subscribers.values())

    def _deliver(self, subscriptions: Set[Subscription], event: Event) -> None:
        for subscription in subscriptions:
            try:
                subscription.loop.call_soon_threadsafe(subscription.offer, event)
            except RuntimeError:
                pass      # that loop has closed: the subscriber is gone

    def publish(self, event: Event) -> None:
        """Send an event to everyone watching ``event['document_id']``."""
        with self._lock:
            targets = set(self._subscribers.get(event['document_id'], ()))
        self._deliver(targets, event)

    def publish_to_all(self, event: Event) -> None:
        with self._lock:
            targets = {s for group in self._subscribers.values() for s in group}
        self._deliver(targets, event)


def saved_event(response: Dict[str, Any]) -> Event:
    return {'type': 'response_saved', 'document_id': response['document_id'], 'response': response}


# Called with the notification's payload; returns the full response, or None to ignore it.
Resolver = Callable[[Dict[str, Any]], Awaitable[Optional[Dict[str, Any]]]]

MAX_RETRY_SECONDS = 10


async def listen_for_saves(conninfo: str, channel: str, resolve: Resolver, hub: LiveHub) -> None:
    """
    Feed the hub from PostgreSQL notifications until cancelled.

    If the database connection drops, reconnect with a growing pause. Anything saved
    while it was down was missed, so once reconnected every client is told to refetch.
    """
    import psycopg

    delay = 1.0
    was_down = False
    while True:
        try:
            async with await psycopg.AsyncConnection.connect(conninfo, autocommit=True) as conn:
                await conn.execute(f"LISTEN {channel}")
                logger.info("Listening for %s notifications", channel)
                if was_down:
                    hub.publish_to_all({'type': 'resync'})
                    was_down = False
                delay = 1.0
                async for notification in conn.notifies():
                    try:
                        payload = json.loads(notification.payload)
                        response = await resolve(payload)
                    except Exception:
                        logger.exception("Could not read a %s notification", channel)
                        continue
                    if response is not None:
                        hub.publish(saved_event(response))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            was_down = True
            logger.warning("Lost the %s listener (%s); retrying in %.0fs", channel, exc, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_RETRY_SECONDS)

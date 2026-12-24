"""Persisted event bus (`event_logs`) with owner/scope isolation, paginated SSE replay & `event: message`."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from ..db.repositories import EventLogsRepository


class EventBus:
    """Persists domain events to SQLite and fans them out losslessly to live SSE subscribers."""

    def __init__(self, repo: EventLogsRepository, *, max_queue_size: int = 256) -> None:
        self.repo = repo
        self.max_queue_size = max_queue_size
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    async def publish(
        self,
        *,
        level: str = "info",
        event_type: str,
        message: str,
        entity_id: str | None = None,
        owner: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = await self.repo.append(
            level=level,
            event_type=event_type,
            message=message,
            entity_id=entity_id,
            owner=owner,
            payload=payload,
        )
        for queue in list(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                pass
        return event

    async def replay(
        self,
        *,
        after_id: int = 0,
        limit: int = 100,
        owner: str | None = None,
    ) -> list[dict[str, Any]]:
        return await self.repo.list_after(after_id=after_id, limit=limit, owner=owner)

    async def recent(
        self, *, limit: int = 50, owner: str | None = None
    ) -> list[dict[str, Any]]:
        return await self.repo.list_recent(limit=limit, owner=owner)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self.max_queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    @staticmethod
    def format_sse(event: dict[str, Any]) -> str:
        """Emit standard `event: message` frames with domain `type` inside JSON so EventSource.onmessage receives all events."""
        event_id = event.get("id", "")
        data = json.dumps(event, ensure_ascii=False, default=str)
        return f"id: {event_id}\nevent: message\ndata: {data}\n\n"

    @staticmethod
    def _visible_to_owner(event: dict[str, Any], owner: str | None) -> bool:
        if owner is None:
            return True
        ev_owner = event.get("owner")
        if ev_owner is None:
            payload = event.get("payload")
            if isinstance(payload, dict) and payload.get("owner"):
                ev_owner = payload.get("owner")
        return ev_owner is None or str(ev_owner) == owner

    async def _replay_paginated(
        self,
        *,
        after_id: int,
        page_size: int = 200,
        owner: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        cursor = max(0, int(after_id))
        while True:
            batch = await self.replay(after_id=cursor, limit=page_size, owner=owner)
            if not batch:
                break
            for ev in batch:
                ev_id = int(ev.get("id", 0))
                if ev_id > cursor:
                    cursor = ev_id
                    yield ev
            if len(batch) < page_size:
                break

    async def stream_sse(
        self,
        *,
        after_id: int = 0,
        ping_interval_s: float = 15.0,
        owner: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield formatted SSE chunks with owner-filtered paginated replay, gap backfill, and keep-alive pings."""
        queue = self.subscribe()
        last_sent_id = max(0, int(after_id))
        try:
            if last_sent_id > 0:
                async for ev in self._replay_paginated(
                    after_id=last_sent_id, page_size=200, owner=owner
                ):
                    ev_id = int(ev.get("id", 0))
                    if ev_id > last_sent_id:
                        last_sent_id = ev_id
                        yield self.format_sse(ev)

            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=ping_interval_s)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue

                ev_id = int(ev.get("id", 0))
                if ev_id <= last_sent_id:
                    continue

                if last_sent_id > 0 and ev_id > last_sent_id + 1:
                    async for missed in self._replay_paginated(
                        after_id=last_sent_id, page_size=200, owner=owner
                    ):
                        m_id = int(missed.get("id", 0))
                        if m_id > last_sent_id:
                            last_sent_id = m_id
                            yield self.format_sse(missed)
                            if last_sent_id >= ev_id:
                                break

                if ev_id > last_sent_id:
                    last_sent_id = ev_id
                    if self._visible_to_owner(ev, owner):
                        yield self.format_sse(ev)
        finally:
            self.unsubscribe(queue)

"""Persisted event bus with split admin/owner fan-out, filter-before-serialize, named heartbeats, watermarks & resync_required."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from ..db.repositories import EventLogsRepository
from ..observability.redact import redact_payload, redact_sensitive

_CLOSE_SENTINEL: dict[str, Any] = {"__sse_close__": True}
_RESYNC_SENTINEL: dict[str, Any] = {"__sse_resync__": True}
SSE_HEARTBEAT_INTERVAL_S: float = 12.0
WATERMARK_CACHE_TTL_S: float = 1.0


class EventBus:
    """Persists domain events to SQLite and fans them out via split admin/owner queues."""

    def __init__(self, repo: EventLogsRepository, *, max_queue_size: int = 256) -> None:
        self.repo = repo
        self.max_queue_size = max(16, int(max_queue_size))
        self.event_epoch: str = uuid.uuid4().hex[:12]
        self._admin_subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self._owner_subs: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._queue_meta: dict[asyncio.Queue[dict[str, Any]], tuple[bool, str | None]] = {}
        self._wm_cache_val: int | None = None
        self._wm_cache_mono: float = 0.0
        self._wm_inflight: asyncio.Task[int] | None = None

    def rotate_epoch(self) -> str:
        """Rotate event_epoch (e.g. after DB restore) so SSE clients resync cursors."""
        self.event_epoch = uuid.uuid4().hex[:12]
        self._wm_cache_val = None
        self._wm_cache_mono = 0.0
        return self.event_epoch

    @property
    def subscriber_count(self) -> int:
        owner_total = sum(len(qs) for qs in self._owner_subs.values())
        return len(self._admin_subs) + owner_total

    def _enqueue_or_resync(self, queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        if queue.full():
            # Drain oldest and flag resync_required so client never silently misses events.
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                queue.put_nowait(_RESYNC_SENTINEL)
            except asyncio.QueueFull:
                pass
            return
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass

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
        safe_message = redact_sensitive(message)
        safe_payload = redact_payload(payload) if payload is not None else None
        event = await self.repo.append(
            level=level,
            event_type=event_type,
            message=safe_message,
            entity_id=entity_id,
            owner=owner,
            payload=safe_payload,
        )

        # Filter BEFORE delivery/serialization: admins receive all; owner subs receive only matching owner or broadcast (owner=None).
        for queue in list(self._admin_subs):
            self._enqueue_or_resync(queue, event)

        ev_owner = event.get("owner")
        if ev_owner is None:
            for owner_queues in list(self._owner_subs.values()):
                for queue in list(owner_queues):
                    self._enqueue_or_resync(queue, event)
        else:
            target_queues = self._owner_subs.get(str(ev_owner))
            if target_queues:
                for queue in list(target_queues):
                    self._enqueue_or_resync(queue, event)

        ev_id_raw = event.get("id")
        if ev_id_raw is not None:
            ev_id_int = int(ev_id_raw)
            if self._wm_cache_val is None or ev_id_int > self._wm_cache_val:
                self._wm_cache_val = ev_id_int
                self._wm_cache_mono = time.monotonic()

        return event

    async def _fetch_watermark_raw(self) -> int:
        fn = getattr(self.repo, "get_watermark", None)
        if callable(fn):
            return int(await fn())
        recent = await self.repo.list_recent(limit=1)
        return int(recent[0]["id"]) if recent else 0

    async def get_watermark(self, *, use_cache: bool = False) -> int:
        if use_cache and self._wm_cache_val is not None:
            if (time.monotonic() - self._wm_cache_mono) < WATERMARK_CACHE_TTL_S:
                return self._wm_cache_val
        if use_cache:
            if self._wm_inflight is None or self._wm_inflight.done():
                self._wm_inflight = asyncio.create_task(self._fetch_watermark_raw())
            try:
                val = int(await asyncio.shield(self._wm_inflight))
            finally:
                if self._wm_inflight is not None and self._wm_inflight.done():
                    self._wm_inflight = None
            self._wm_cache_val = val
            self._wm_cache_mono = time.monotonic()
            return val
        val = await self._fetch_watermark_raw()
        self._wm_cache_val = val
        self._wm_cache_mono = time.monotonic()
        return val

    async def get_oldest_available_id(self) -> int:
        fn = getattr(self.repo, "get_oldest_id", None)
        if callable(fn):
            return int(await fn())
        return 0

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

    def subscribe(
        self,
        *,
        owner: str | None = None,
        is_admin: bool | None = None,
    ) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self.max_queue_size)
        admin_flag = (owner is None) if is_admin is None else bool(is_admin)
        if admin_flag:
            self._admin_subs.add(queue)
            self._queue_meta[queue] = (True, None)
        else:
            owner_key = str(owner or "")
            self._owner_subs.setdefault(owner_key, set()).add(queue)
            self._queue_meta[queue] = (False, owner_key)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        meta = self._queue_meta.pop(queue, None)
        if meta is None:
            self._admin_subs.discard(queue)
            for owner_key in list(self._owner_subs):
                self._owner_subs[owner_key].discard(queue)
                if not self._owner_subs[owner_key]:
                    self._owner_subs.pop(owner_key, None)
            return
        is_admin, owner_key = meta
        if is_admin:
            self._admin_subs.discard(queue)
        elif owner_key is not None:
            bucket = self._owner_subs.get(owner_key)
            if bucket is not None:
                bucket.discard(queue)
                if not bucket:
                    self._owner_subs.pop(owner_key, None)

    @staticmethod
    def format_sse(event: dict[str, Any], *, event_epoch: str | None = None) -> str:
        """Emit standard `event: message` frames with `event_epoch` so EventSource.onmessage receives all domain events."""
        event_id = event.get("id", "")
        out = dict(event)
        if event_epoch is not None and "event_epoch" not in out:
            out["event_epoch"] = event_epoch
        data = json.dumps(out, ensure_ascii=False, default=str)
        return f"id: {event_id}\nevent: message\ndata: {data}\n\n"

    @staticmethod
    def format_heartbeat(
        *,
        watermark: int,
        ts_ms: int | None = None,
        event_epoch: str | None = None,
    ) -> str:
        """Emit named `event: heartbeat` frame (distinct from comment pings) for browser dead-connection detection."""
        payload: dict[str, Any] = {
            "ts": int(ts_ms if ts_ms is not None else time.time() * 1000),
            "watermark": int(watermark),
        }
        if event_epoch is not None:
            payload["event_epoch"] = event_epoch
        return f"event: heartbeat\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"

    @staticmethod
    def format_resync_required(
        *,
        reason: str,
        after_id: int,
        watermark: int,
        oldest_available_id: int | None = None,
        event_epoch: str | None = None,
    ) -> str:
        """Emit named `event: resync_required` instructing client to re-fetch `/api/v1/state`."""
        payload: dict[str, Any] = {
            "reason": reason,
            "after_id": int(after_id),
            "watermark": int(watermark),
        }
        if oldest_available_id is not None:
            payload["oldest_available_id"] = int(oldest_available_id)
        if event_epoch is not None:
            payload["event_epoch"] = event_epoch
        return f"event: resync_required\ndata: {json.dumps(payload, separators=(',', ':'))}\n\n"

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
        ping_interval_s: float = SSE_HEARTBEAT_INTERVAL_S,
        owner: str | None = None,
        is_admin: bool | None = None,
        connections: Any | None = None,
        connection_owner: str | None = None,
        session_jti: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield SSE chunks with split fan-out, immediate initial heartbeat, monotonic anti-starvation scheduling, and resync."""
        queue = self.subscribe(owner=owner, is_admin=is_admin)
        last_sent_id = max(0, int(after_id))
        conn_handle_id: int | None = None
        interval_s = max(0.05, float(ping_interval_s))

        if connections is not None and (connection_owner or owner):
            async def _close_sse(_code: int, _reason: str) -> None:
                while not queue.empty():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                try:
                    queue.put_nowait(_CLOSE_SENTINEL)
                except asyncio.QueueFull:
                    pass

            conn_handle_id = connections.register_sse(
                owner=str(connection_owner or owner),
                close_fn=_close_sse,
                jti=session_jti,
            )

        try:
            if last_sent_id > 0:
                oldest_id = await self.get_oldest_available_id()
                watermark = await self.get_watermark()
                if oldest_id > 0 and last_sent_id + 1 < oldest_id:
                    yield self.format_resync_required(
                        reason="cursor_pruned",
                        after_id=last_sent_id,
                        watermark=watermark,
                        oldest_available_id=oldest_id,
                        event_epoch=self.event_epoch,
                    )
                    last_sent_id = watermark
                else:
                    async for ev in self._replay_paginated(
                        after_id=last_sent_id, page_size=200, owner=owner
                    ):
                        ev_id = int(ev.get("id", 0))
                        if ev_id > last_sent_id:
                            last_sent_id = ev_id
                            yield self.format_sse(ev, event_epoch=self.event_epoch)

            # Immediately send initial named heartbeat so client locks onto string event_epoch & liveness (BP-OPS-MAJ-04)
            init_wm = await self.get_watermark(use_cache=True)
            yield self.format_heartbeat(
                watermark=max(last_sent_id, init_wm),
                event_epoch=self.event_epoch,
            )
            next_hb_mono = time.monotonic() + interval_s

            while True:
                now_mono = time.monotonic()
                remaining_s = next_hb_mono - now_mono
                if remaining_s <= 0.0:
                    watermark = await self.get_watermark(use_cache=True)
                    yield self.format_heartbeat(
                        watermark=max(last_sent_id, watermark),
                        event_epoch=self.event_epoch,
                    )
                    next_hb_mono = time.monotonic() + interval_s
                    continue

                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=remaining_s)
                except asyncio.TimeoutError:
                    watermark = await self.get_watermark(use_cache=True)
                    yield self.format_heartbeat(
                        watermark=max(last_sent_id, watermark),
                        event_epoch=self.event_epoch,
                    )
                    next_hb_mono = time.monotonic() + interval_s
                    continue

                if ev is _CLOSE_SENTINEL or ev.get("__sse_close__"):
                    break

                if ev is _RESYNC_SENTINEL or ev.get("__sse_resync__"):
                    watermark = await self.get_watermark()
                    yield self.format_resync_required(
                        reason="queue_overflow",
                        after_id=last_sent_id,
                        watermark=watermark,
                        event_epoch=self.event_epoch,
                    )
                    last_sent_id = watermark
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
                            yield self.format_sse(missed, event_epoch=self.event_epoch)
                            if last_sent_id >= ev_id:
                                break

                if ev_id > last_sent_id:
                    last_sent_id = ev_id
                    if self._visible_to_owner(ev, owner):
                        yield self.format_sse(ev, event_epoch=self.event_epoch)
        finally:
            if connections is not None and conn_handle_id is not None:
                connections.unregister(conn_handle_id)
            self.unsubscribe(queue)

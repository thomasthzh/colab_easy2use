"""Neutral core notification sink protocol, durable event types, and core_outbox dispatcher."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ..observability.redact import redact_payload

logger = logging.getLogger(__name__)

CORE_OUTBOX_TOPIC_REVOKE: str = "REVOKE_OWNER_TERMINATE"
CORE_OUTBOX_TOPIC_NOTIFICATION: str = "NOTIFICATION_EVENT"

OutboxStatus = Literal["PENDING", "IN_FLIGHT", "DONE", "DEAD"]

NotificationEventType = Literal[
    "access_requested",
    "member_approved",
    "quota_warning_80",
    "quota_exhausted_100",
    "session_killed_quota",
    "session_killed_revoked",
    "cleanup_pending_alert",
    "cleanup_recovered",
    "license_expiring",
]

VALID_NOTIFICATION_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "access_requested",
        "member_approved",
        "quota_warning_80",
        "quota_exhausted_100",
        "session_killed_quota",
        "session_killed_revoked",
        "cleanup_pending_alert",
        "cleanup_recovered",
        "license_expiring",
    }
)

OUTBOX_RETRY_BACKOFF_MS: tuple[int, ...] = (5_000, 15_000, 60_000, 300_000)
OUTBOX_MAX_ATTEMPTS: int = 8


@dataclass(frozen=True)
class NotificationEvent:
    """Durable redacted notification event persisted via core_outbox and dispatched to sinks."""

    event_type: NotificationEventType
    principal_id: str
    dedupe_key: str  # Persisted in core_outbox & idempotently deduplicated by sink
    occurred_at_ms: int  # UTC epoch milliseconds
    payload: dict[str, Any] = field(default_factory=dict)  # Redacted; ZERO plaintext OTP/tokens/global balance

    def __post_init__(self) -> None:
        if self.event_type not in VALID_NOTIFICATION_EVENT_TYPES:
            raise ValueError(f"Unsupported notification event_type: {self.event_type!r}")
        if not self.principal_id:
            raise ValueError("NotificationEvent.principal_id must be non-empty")
        if not self.dedupe_key:
            raise ValueError("NotificationEvent.dedupe_key must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "principal_id": self.principal_id,
            "dedupe_key": self.dedupe_key,
            "occurred_at_ms": int(self.occurred_at_ms),
            "payload": redact_payload(dict(self.payload)),
        }

    def to_outbox_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_outbox_json(cls, raw: str) -> NotificationEvent:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Serialized NotificationEvent must be a JSON object")
        payload = data.get("payload")
        return cls(
            event_type=data["event_type"],
            principal_id=str(data["principal_id"]),
            dedupe_key=str(data["dedupe_key"]),
            occurred_at_ms=int(data["occurred_at_ms"]),
            payload=dict(payload) if isinstance(payload, dict) else {},
        )


@dataclass(frozen=True)
class CoreOutboxItem:
    """Durable row contract matching the core_outbox SQLite table."""

    id: int
    topic: str
    owner: str
    dedupe_key: str
    payload_json: str
    status: OutboxStatus
    attempt_count: int
    next_attempt_at_ms: int
    lease_until_ms: int | None
    last_error_code: str | None
    created_at_ms: int
    updated_at_ms: int


@runtime_checkable
class NotificationSink(Protocol):
    """Neutral core notification contract; fed asynchronously from core_outbox."""

    async def emit(self, event: NotificationEvent) -> None: ...


class NullNotificationSink:
    """Default no-op NotificationSink used when no external notification plugin is attached."""

    async def emit(self, event: NotificationEvent) -> None:
        return None


class CompositeNotificationSink:
    """Fan-out sink forwarding a NotificationEvent to multiple registered sinks."""

    def __init__(self, sinks: tuple[NotificationSink, ...] = ()) -> None:
        self._sinks: list[NotificationSink] = list(sinks)

    def add_sink(self, sink: NotificationSink) -> None:
        if sink not in self._sinks:
            self._sinks.append(sink)

    async def emit(self, event: NotificationEvent) -> None:
        errors: list[Exception] = []
        for sink in tuple(self._sinks):
            try:
                await sink.emit(event)
            except Exception as exc:
                logger.warning("NotificationSink %r failed for %s: %s", sink, event.dedupe_key, exc)
                errors.append(exc)
        if errors:
            raise errors[0]


RevokeHandler = Callable[[str, dict[str, Any]], Awaitable[None]]


class CoreOutboxDispatcher:
    """Durable at-least-once background dispatcher for core_outbox rows (revoke + notifications)."""

    def __init__(
        self,
        outbox_repo: Any,
        *,
        sink: NotificationSink | None = None,
        revoke_handler: RevokeHandler | None = None,
        poll_interval_s: float = 5.0,
        max_attempts: int = OUTBOX_MAX_ATTEMPTS,
    ) -> None:
        self._outbox = outbox_repo
        self._sink: NotificationSink = sink or NullNotificationSink()
        self._revoke_handler = revoke_handler
        self._poll_interval_s = max(0.25, float(poll_interval_s))
        self._max_attempts = max(1, int(max_attempts))
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()

    def set_sink(self, sink: NotificationSink) -> None:
        self._sink = sink

    def set_revoke_handler(self, handler: RevokeHandler) -> None:
        self._revoke_handler = handler

    def notify_new_work(self) -> None:
        self._wake_event.set()

    async def enqueue_notification(self, event: NotificationEvent, *, conn: Any = None) -> int:
        item_id = await self._outbox.enqueue(
            topic=CORE_OUTBOX_TOPIC_NOTIFICATION,
            owner=event.principal_id,
            dedupe_key=event.dedupe_key,
            payload=event.to_dict(),
            conn=conn,
        )
        self.notify_new_work()
        return int(item_id)

    async def drain_once(self, *, limit: int = 20) -> int:
        items = await self._outbox.claim_due(limit=limit, lease_ms=30_000)
        processed = 0
        for item in items:
            item_id = int(item["id"])
            topic = str(item["topic"])
            attempts = int(item.get("attempt_count") or 1)
            try:
                if topic == CORE_OUTBOX_TOPIC_NOTIFICATION:
                    ev = NotificationEvent.from_outbox_json(str(item["payload_json"]))
                    await self._sink.emit(ev)
                elif topic == CORE_OUTBOX_TOPIC_REVOKE:
                    if self._revoke_handler is not None:
                        payload = json.loads(str(item["payload_json"]) or "{}")
                        await self._revoke_handler(str(item["owner"]), payload)
                await self._outbox.mark_done(item_id)
                processed += 1
            except Exception as exc:
                err_code = type(exc).__name__
                if attempts >= self._max_attempts:
                    await self._outbox.mark_dead(item_id, error_code=err_code)
                else:
                    idx = min(attempts - 1, len(OUTBOX_RETRY_BACKOFF_MS) - 1)
                    await self._outbox.mark_retry(
                        item_id,
                        error_code=err_code,
                        delay_ms=OUTBOX_RETRY_BACKOFF_MS[idx],
                    )
        return processed

    async def start_loop(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._task = asyncio.create_task(self._run_loop(), name="colab-core-outbox-dispatcher")

    async def stop_loop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await self.drain_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("CoreOutboxDispatcher tick failed: %s", exc)
            self._wake_event.clear()
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=self._poll_interval_s)
            except asyncio.TimeoutError:
                continue

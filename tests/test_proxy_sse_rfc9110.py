"""Round-3 RFC 9110 Static Negotiation, Dot-Segment/Sidecar 404, HTTP Proxy Timeouts & SSE 12s/event_epoch Tests."""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from starlette.requests import Request

from colab_easy2use.proxy.http import (
    ProxyTarget,
    _resolve_proxy_timeouts,
    proxy_http_request,
)
from colab_easy2use.services.events import SSE_HEARTBEAT_INTERVAL_S


@pytest.mark.asyncio
async def test_static_rfc9110_q_weights_406_weak_multi_wildcard_etag_304_and_404_guards(
    app_context_factory,
) -> None:
    """Verify RFC 9110 Accept-Encoding q=0/406, weak/multi/* If-None-Match 304, and 404 on .br/.gz & dot-segments."""
    async with app_context_factory() as ctx:
        css_url = "/assets/design-tokens.css"

        # 1) br;q=0, gzip -> MUST NOT serve br; MUST serve gzip + Vary: Accept-Encoding
        r_gz = await ctx.client.get(css_url, headers={"Accept-Encoding": "br;q=0, gzip"})
        assert r_gz.status_code == 200
        assert r_gz.headers.get("content-encoding") == "gzip"
        assert "accept-encoding" in (r_gz.headers.get("vary") or "").lower()
        etag_gz = r_gz.headers.get("etag")
        assert etag_gz and etag_gz.startswith('"') and etag_gz.endswith('"')

        # RFC 9110: br;q=0, gzip;q=0.8 gives implicit identity q=1.0 > gzip q=0.8 -> identity
        r_id = await ctx.client.get(css_url, headers={"Accept-Encoding": "br;q=0, gzip;q=0.8"})
        assert r_id.status_code == 200
        assert r_id.headers.get("content-encoding") is None

        # 2) All encodings rejected with q=0 -> 406 Not Acceptable
        r_406 = await ctx.client.get(css_url, headers={"Accept-Encoding": "br;q=0, gzip;q=0, identity;q=0"})
        assert r_406.status_code == 406

        r_406_star = await ctx.client.get(css_url, headers={"Accept-Encoding": "*;q=0"})
        assert r_406_star.status_code == 406

        # 3) RFC 9110 If-None-Match: exact, weak W/"...", multi-list, and * -> 304 with 0 body bytes
        for inm in (
            etag_gz,
            f"W/{etag_gz}",
            f'"other-etag", W/{etag_gz}, "third"',
            "*",
        ):
            r_304 = await ctx.client.get(
                css_url,
                headers={"Accept-Encoding": "br;q=0, gzip", "If-None-Match": inm},
            )
            assert r_304.status_code == 304, f"If-None-Match={inm!r} expected 304, got {r_304.status_code}"
            assert r_304.content == b""

        # 4) BP-OPS-MAJ-06: Direct .br/.gz sidecar and dot-segment paths MUST return 404
        for forbidden_static in (
            "/assets/design-tokens.css.br",
            "/assets/design-tokens.css.gz",
            "/.vite/manifest.json",
            "/.vite-manifest.json",
            "/assets/.hidden.js",
        ):
            r_404 = await ctx.client.get(forbidden_static, headers={"Accept": "application/json"})
            assert r_404.status_code == 404, f"{forbidden_static} must return 404, got {r_404.status_code}"


@pytest.mark.asyncio
async def test_api_json_gzip_middleware_respects_q0(app_context_factory) -> None:
    """Pure ASGI ApiJsonGzipMiddleware honors gzip;q=0 and emits gzip + Vary when accepted on >=1KB JSON."""
    async with app_context_factory() as ctx:
        # /api/v1/recipes JSON is > 1 KiB
        r_plain = await ctx.client.get("/api/v1/recipes", headers={"Accept-Encoding": "gzip;q=0"})
        assert r_plain.status_code == 200
        assert r_plain.headers.get("content-encoding") is None

        r_gzip = await ctx.client.get("/api/v1/recipes", headers={"Accept-Encoding": "gzip"})
        assert r_gzip.status_code == 200
        if len(r_plain.content) >= 1024:
            assert r_gzip.headers.get("content-encoding") == "gzip"
            assert "accept-encoding" in (r_gzip.headers.get("vary") or "").lower()


def _make_proxy_request(
    method: str = "GET",
    path: str = "/comfy/",
    headers: list[tuple[bytes, bytes]] | None = None,
) -> Request:
    scope = {
        "type": "http",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": headers or [(b"host", b"127.0.0.1:18990"), (b"accept", b"application/json")],
        "client": ("127.0.0.1", 55555),
        "server": ("127.0.0.1", 18990),
        "app": SimpleNamespace(state=SimpleNamespace(app_state=None)),
    }

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    return Request(scope, _receive)


def test_proxy_timeout_resolution_matrix() -> None:
    """BP-OPS-MAJ-03: Verify per-tool connect=3s, pool=10s, write=120s, read=120/300/600s & explicit SSE read=None."""
    req_std = _make_proxy_request(path="/llama/api/status")
    req_sse = _make_proxy_request(
        path="/llama/v1/chat/completions",
        headers=[(b"accept", b"text/event-stream")],
    )

    t_marimo, fb_marimo = _resolve_proxy_timeouts(ProxyTarget("marimo", "Marimo", 18781, True, False), req_std, "/marimo/lora/", None)
    assert t_marimo == {"connect": 3.0, "read": 120.0, "write": 120.0, "pool": 10.0}
    assert fb_marimo is None

    t_comfy, _ = _resolve_proxy_timeouts(ProxyTarget("comfy", "ComfyUI", 18783), req_std, "/prompt", None)
    assert t_comfy["read"] == 300.0

    t_webui, _ = _resolve_proxy_timeouts(ProxyTarget("webui", "Open WebUI", 18785), req_std, "/api/chat", None)
    assert t_webui["read"] == 300.0

    t_llama, _ = _resolve_proxy_timeouts(ProxyTarget("llama", "LLaMA", 18782), req_std, "/api/run", None)
    assert t_llama["read"] == 600.0

    t_sse, fb_sse = _resolve_proxy_timeouts(ProxyTarget("llama", "LLaMA", 18782), req_sse, "/v1/chat/completions", None)
    assert t_sse["read"] is None
    assert fb_sse is not None and fb_sse > 0.0


@pytest.mark.asyncio
async def test_proxy_http_pre_header_504_503_502_and_post_header_clean_stream_abort() -> None:
    """BP-OPS-MAJ-03: Pre-header ReadTimeout->504 (NO Retry-After), Pool/Connect->503, Protocol->502; post-header abort closes cleanly."""
    target = ProxyTarget("comfy", "ComfyUI", 18783)

    class _RaiseTransport(httpx.AsyncBaseTransport):
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            raise self._exc

    # 1) ReadTimeout -> 504 with NO Retry-After
    r_504 = await proxy_http_request(
        _make_proxy_request(),
        target,
        "/",
        transport=_RaiseTransport(httpx.ReadTimeout("upstream read timeout")),  # type: ignore[arg-type]
    )
    assert r_504.status_code == 504
    assert "retry-after" not in {k.lower() for k in r_504.headers.keys()}

    # 2) WriteTimeout -> 504 with NO Retry-After
    r_504w = await proxy_http_request(
        _make_proxy_request(),
        target,
        "/",
        transport=_RaiseTransport(httpx.WriteTimeout("upstream write timeout")),  # type: ignore[arg-type]
    )
    assert r_504w.status_code == 504
    assert "retry-after" not in {k.lower() for k in r_504w.headers.keys()}

    # 3) PoolTimeout -> 503 busy; ConnectError -> 503 offline; RemoteProtocolError -> 502
    r_pool = await proxy_http_request(
        _make_proxy_request(),
        target,
        "/",
        transport=_RaiseTransport(httpx.PoolTimeout("pool exhausted")),  # type: ignore[arg-type]
    )
    assert r_pool.status_code == 503 and r_pool.headers.get("x-colab-upstream-state") == "busy"

    r_conn = await proxy_http_request(
        _make_proxy_request(),
        target,
        "/",
        transport=_RaiseTransport(httpx.ConnectError("refused")),  # type: ignore[arg-type]
    )
    assert r_conn.status_code == 503 and r_conn.headers.get("x-colab-upstream-state") == "offline"

    r_proto = await proxy_http_request(
        _make_proxy_request(),
        target,
        "/",
        transport=_RaiseTransport(httpx.RemoteProtocolError("bad chunk")),  # type: ignore[arg-type]
    )
    assert r_proto.status_code == 502

    # 4) Post-headers mid-stream error -> status stays 200, yields initial chunk, aborts cleanly, closes upstream stream
    closed_flag = {"closed": False}

    class _MidStreamFailStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"chunk-1"
            raise httpx.ReadError("mid-stream disconnect")

        async def aclose(self) -> None:
            closed_flag["closed"] = True

    class _StreamTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/plain"},
                stream=_MidStreamFailStream(),
            )

    activity_calls: list[str] = []
    r_stream = await proxy_http_request(
        _make_proxy_request(),
        target,
        "/",
        transport=_StreamTransport(),  # type: ignore[arg-type]
        on_activity=activity_calls.append,
    )
    assert r_stream.status_code == 200
    collected: list[bytes] = []
    async for part in r_stream.body_iterator:
        collected.append(bytes(part) if not isinstance(part, bytes) else part)
    assert collected == [b"chunk-1"]
    assert closed_flag["closed"] is True
    assert activity_calls == ["proxy:comfy"]


@pytest.mark.asyncio
async def test_sse_12s_ssot_immediate_named_heartbeat_string_event_epoch_and_no_connection_header(
    app_context_factory,
) -> None:
    """C-11 / BP-OPS-MAJ-04: SSE_HEARTBEAT_INTERVAL_S=12s, string 12-hex event_epoch, immediate heartbeat, no Connection: keep-alive."""
    assert SSE_HEARTBEAT_INTERVAL_S == 12.0

    async with app_context_factory() as ctx:
        st_resp = await ctx.client.get("/api/v1/state")
        assert st_resp.status_code == 200
        state_json = st_resp.json()
        epoch = state_json.get("event_epoch")
        assert isinstance(epoch, str) and re.fullmatch(r"[0-9a-f]{12}", epoch), (
            f"Expected 12-char hex string event_epoch, got {epoch!r}"
        )

        # Stream first SSE chunk directly from state.events.stream_sse and also verify endpoint response headers
        gen = ctx.state.events.stream_sse(after_id=0, ping_interval_s=SSE_HEARTBEAT_INTERVAL_S)
        try:
            first_chunk = await asyncio.wait_for(gen.__anext__(), timeout=2.0)
        finally:
            await gen.aclose()
        assert first_chunk.startswith("event: heartbeat\n"), f"Expected immediate named heartbeat, got: {first_chunk!r}"
        data_line = next(line for line in first_chunk.splitlines() if line.startswith("data: "))
        hb_payload = json.loads(data_line[6:])
        assert hb_payload["event_epoch"] == epoch
        assert isinstance(hb_payload["watermark"], int)

        # Verify /api/v1/events/stream ASGI response headers & immediate first chunk without infinite stream blocking
        disconnect_ev = asyncio.Event()
        got_first_chunk = asyncio.Event()
        captured_start: dict[str, Any] = {}
        captured_chunks: list[bytes] = []

        async def _sse_receive():
            await disconnect_ev.wait()
            return {"type": "http.disconnect"}

        async def _sse_send(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                captured_start.update(msg)
            elif msg["type"] == "http.response.body":
                body = bytes(msg.get("body") or b"")
                if body:
                    captured_chunks.append(body)
                    got_first_chunk.set()
                    disconnect_ev.set()

        sse_scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/events/stream",
            "raw_path": b"/api/v1/events/stream",
            "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:18990"), (b"accept", b"text/event-stream")],
            "client": ("127.0.0.1", 55555),
            "server": ("127.0.0.1", 18990),
        }
        sse_task = asyncio.create_task(ctx.app(sse_scope, _sse_receive, _sse_send))
        await asyncio.wait_for(got_first_chunk.wait(), timeout=3.0)
        try:
            await asyncio.wait_for(sse_task, timeout=2.0)
        except asyncio.TimeoutError:
            sse_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await sse_task

        assert captured_start.get("status") == 200
        lower_hdrs = {
            k.lower().decode("latin-1"): v.decode("latin-1")
            for k, v in (captured_start.get("headers") or [])
        }
        assert "connection" not in lower_hdrs, f"RFC 9113 forbids Connection header in SSE response: {lower_hdrs}"
        assert "no-cache" in lower_hdrs.get("cache-control", "").lower()
        assert lower_hdrs.get("x-accel-buffering") == "no"
        first_text = captured_chunks[0].decode("utf-8")
        assert first_text.startswith("event: heartbeat\n")

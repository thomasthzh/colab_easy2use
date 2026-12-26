"""Round-3 Marimo 0.26.1 Dual-Lab ASGI Security, Healthz, Origin, Cookie & Recipe Parity Tests (C-05 / BP-OPS-BLK-05)."""

from __future__ import annotations

import ast
import json
import secrets
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

import marimo_asgi  # noqa: E402


class _FakeMarimoBuilder:
    """Deterministic builder stub verifying exact create_asgi_app(include_code=False) + dual explicit mounts."""

    def __init__(self, *, include_code: bool) -> None:
        self.include_code = include_code
        self.mounts: list[tuple[str, str]] = []
        self.received_scopes: list[dict[str, Any]] = []

    def with_app(self, *, path: str, root: str) -> "_FakeMarimoBuilder":
        self.mounts.append((path, root))
        return self

    def build(self):
        builder = self

        async def _inner(scope, receive, send):
            builder.received_scopes.append(
                {
                    "type": scope.get("type"),
                    "path": scope.get("path"),
                    "query_string": scope.get("query_string") or b"",
                    "headers": list(scope.get("headers") or []),
                }
            )
            if scope["type"] == "websocket":
                await send({"type": "websocket.accept"})
                await send(
                    {
                        "type": "websocket.send",
                        "text": json.dumps(
                            {
                                "path": scope.get("path"),
                                "query_string": (scope.get("query_string") or b"").decode("utf-8"),
                            }
                        ),
                    }
                )
                await send({"type": "websocket.close", "code": 1000})
                return
            body = json.dumps(
                {
                    "ok": True,
                    "path": scope.get("path"),
                    "query_string": (scope.get("query_string") or b"").decode("utf-8"),
                    "cookie_header": dict(
                        (k.lower().decode("latin-1"), v.decode("latin-1"))
                        for k, v in (scope.get("headers") or [])
                    ).get("cookie"),
                }
            ).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})

        return _inner


class _FakeMarimoModule:
    def __init__(self) -> None:
        self.last_builder: _FakeMarimoBuilder | None = None

    def create_asgi_app(self, *, include_code: bool = True) -> _FakeMarimoBuilder:
        self.last_builder = _FakeMarimoBuilder(include_code=include_code)
        return self.last_builder


async def _run_asgi_http(
    app,
    *,
    method: str = "GET",
    path: str = "/marimo/healthz",
    query_string: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    client: tuple[str, int] = ("127.0.0.1", 51234),
) -> tuple[int, dict[str, str], bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string,
        "headers": headers or [(b"host", b"127.0.0.1:18781")],
        "client": client,
        "server": ("127.0.0.1", 18781),
    }
    sent: list[dict[str, Any]] = []

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    await app(scope, _receive, _send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    hdr_map = {k.lower().decode("latin-1"): v.decode("latin-1") for k, v in start.get("headers", [])}
    return int(start["status"]), hdr_map, body


async def _run_asgi_ws(
    app,
    *,
    path: str,
    query_string: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    client: tuple[str, int] = ("127.0.0.1", 51234),
) -> list[dict[str, Any]]:
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string,
        "headers": headers or [(b"host", b"127.0.0.1:18781")],
        "client": client,
        "server": ("127.0.0.1", 18781),
    }
    sent: list[dict[str, Any]] = []

    async def _receive():
        return {"type": "websocket.connect"}

    async def _send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    await app(scope, _receive, _send)
    return sent


@pytest.mark.asyncio
async def test_marimo_asgi_builder_mounts_dual_labs_readonly_and_enforces_security(tmp_path: Path) -> None:
    """BP-OPS-BLK-05: create_asgi_app(include_code=False), explicit dual mounts, Origin, auth, cookie scrub & healthz."""
    fake_mo = _FakeMarimoModule()
    test_tok = secrets.token_urlsafe(12)
    tok_bytes = test_tok.encode("ascii")
    asgi = marimo_asgi.create_marimo_asgi_app(
        allowed_origins=("http://127.0.0.1:18780", "https://lab.example.test"),
        access_token=test_tok,
        marimo_module=fake_mo,
    )
    assert fake_mo.last_builder is not None
    assert fake_mo.last_builder.include_code is False
    assert [p for p, _ in fake_mo.last_builder.mounts] == ["/marimo/lora", "/marimo/diffusion"]

    # 1) Dynamic /marimo/healthz returns 200 real readiness on loopback
    st, hdrs, body = await _run_asgi_http(asgi, path="/marimo/healthz")
    assert st == 200
    payload = json.loads(body.decode("utf-8"))
    assert payload["ok"] is True
    assert payload["mode"] == "run"
    assert payload["include_code"] is False
    assert payload["notebooks"] == {"lora": "ready", "diffusion": "ready"}

    # Non-loopback healthz without token -> 403
    st_remote, _, _ = await _run_asgi_http(
        asgi,
        path="/marimo/healthz",
        client=("198.51.100.10", 44444),
    )
    assert st_remote == 403

    # 2) Strict Origin allowlist blocks wildcard / null / evil origin on HTTP & WS
    for bad_origin in ("https://evil.example", "null", "*"):
        st_bad, _, _ = await _run_asgi_http(
            asgi,
            path="/marimo/lora/",
            headers=[
                (b"host", b"127.0.0.1:18781"),
                (b"origin", bad_origin.encode("ascii")),
                (b"x-colab-marimo-token", tok_bytes),
            ],
        )
        assert st_bad == 403, f"Origin {bad_origin!r} must be rejected on HTTP"

        ws_msgs = await _run_asgi_ws(
            asgi,
            path="/marimo/lora/ws",
            headers=[
                (b"host", b"127.0.0.1:18781"),
                (b"origin", bad_origin.encode("ascii")),
                (b"x-colab-marimo-token", tok_bytes),
            ],
        )
        assert ws_msgs and ws_msgs[0]["type"] == "websocket.close" and ws_msgs[0]["code"] == 4403

    # WS without Origin header -> rejected (require_ws_origin=True)
    ws_no_origin = await _run_asgi_ws(
        asgi,
        path="/marimo/diffusion/ws",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"x-colab-marimo-token", tok_bytes),
        ],
    )
    assert ws_no_origin[0]["type"] == "websocket.close" and ws_no_origin[0]["code"] == 4403

    # 3) Valid Origin + token succeeds on both HTTP and WS, preserves full prefix, and scrubs ALL cookies!
    st_ok, resp_hdrs, body_ok = await _run_asgi_http(
        asgi,
        path="/marimo/lora/",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
            (b"x-colab-marimo-token", tok_bytes),
            (b"cookie", b"colab_easy2use_session=secret123; other_cookie=abc"),
        ],
    )
    assert st_ok == 200
    parsed_ok = json.loads(body_ok.decode("utf-8"))
    assert parsed_ok["path"] == "/marimo/lora/"
    assert parsed_ok["cookie_header"] is None, "All cookies must be scrubbed before inner Marimo app"
    assert resp_hdrs.get("x-content-type-options") == "nosniff"
    assert resp_hdrs.get("x-frame-options") == "SAMEORIGIN"

    ws_ok = await _run_asgi_ws(
        asgi,
        path="/marimo/diffusion/ws",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
            (b"authorization", b"Bearer " + tok_bytes),
            (b"cookie", b"session=secret"),
        ],
    )
    assert ws_ok[0]["type"] == "websocket.accept"
    assert json.loads(ws_ok[1]["text"])["path"] == "/marimo/diffusion/ws"
    last_ws_scope = fake_mo.last_builder.received_scopes[-1]
    assert all(k.lower() != b"cookie" for k, _ in last_ws_scope["headers"])

    # 4) Missing token -> 403
    st_unauth, _, _ = await _run_asgi_http(
        asgi,
        path="/marimo/lora/",
        headers=[(b"host", b"127.0.0.1:18781"), (b"origin", b"https://lab.example.test")],
    )
    assert st_unauth == 403

    # 5) Edit/source/file endpoints blocked (403 readonly_run_mode); unmounted & dot-segment blocked (404)
    for edit_path in (
        "/marimo/lora/api/kernel/save",
        "/marimo/lora/api/kernel/read_code",
        "/marimo/diffusion/api/files/write",
        "/marimo/diffusion/api/ai/prompt",
    ):
        st_ed, _, body_ed = await _run_asgi_http(
            asgi,
            method="POST",
            path=edit_path,
            headers=[
                (b"host", b"127.0.0.1:18781"),
                (b"origin", b"https://lab.example.test"),
                (b"x-colab-marimo-token", tok_bytes),
            ],
        )
        assert st_ed == 403 and json.loads(body_ed)["error"] == "readonly_run_mode"

    for bad_path in ("/marimo/unknown", "/marimo/../etc/passwd", "/marimo/lora/./secret"):
        st_404, _, _ = await _run_asgi_http(
            asgi,
            path=bad_path,
            headers=[
                (b"host", b"127.0.0.1:18781"),
                (b"origin", b"https://lab.example.test"),
                (b"x-colab-marimo-token", tok_bytes),
            ],
        )
        assert st_404 == 404

    # 6) /marimo/ index renders light Warm Lab Paper default & links both labs
    st_idx, _, body_idx = await _run_asgi_http(
        asgi,
        path="/marimo/",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"x-colab-marimo-token", tok_bytes),
        ],
    )
    assert st_idx == 200
    html_idx = body_idx.decode("utf-8")
    assert 'data-theme="light"' in html_idx
    assert "#F5F5F3" in html_idx
    assert "/marimo/lora/" in html_idx and "/marimo/diffusion/" in html_idx
    assert "/favicon-32.png" in html_idx

    # 7) Degraded healthz when a notebook is missing or has invalid syntax -> 503 (never hardcoded "ready")
    bad_nb = tmp_path / "broken_nb.py"
    bad_nb.write_text("def broken(:\n    pass\n", encoding="utf-8")
    degraded_app = marimo_asgi.create_marimo_asgi_app(
        lora_notebook=bad_nb,
        diffusion_notebook=tmp_path / "does_not_exist.py",
        marimo_module=_FakeMarimoModule(),
    )
    st_deg, _, body_deg = await _run_asgi_http(degraded_app, path="/marimo/healthz")
    assert st_deg == 503
    deg_json = json.loads(body_deg.decode("utf-8"))
    assert deg_json["ok"] is False
    assert deg_json["notebooks"]["lora"] == "error"
    assert deg_json["notebooks"]["diffusion"] == "missing"


def test_notebooks_static_ast_ssot_and_light_default_accessibility() -> None:
    """Verify both Marimo notebooks parse cleanly, import SSOT juicer, use html_head.html, light default & accessible SVGs."""
    html_head = NOTEBOOKS_DIR / "html_head.html"
    assert html_head.is_file(), "notebooks/html_head.html missing"
    head_text = html_head.read_text(encoding="utf-8")
    assert "/favicon-32.png" in head_text
    assert 'id="lab-theme-color"' in head_text

    for nb_name, expected_symbol in (
        ("01_lora_and_gpu_lab.py", "compute_lora_math"),
        ("02_diffusion_and_quant_lab.py", "compute_diffusion_spec"),
    ):
        nb_path = NOTEBOOKS_DIR / nb_name
        src = nb_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(nb_path))
        assert "colab_easy2use.services.juicer" in src
        assert expected_symbol in src
        assert 'html_head_file="html_head.html"' in src
        assert "marimo edit" not in src.lower()
        # Warm Lab Paper light default without OS dark override
        assert "#F5F5F3" in src
        assert "prefers-color-scheme: dark" not in src
        # Accessible visualization semantics (SVG <title>/<desc> or ARIA role="img" + aria-label)
        if "<svg" in src:
            assert "<title" in src and "<desc" in src
        else:
            assert 'role="img"' in src and "aria-label=" in src


@pytest.mark.asyncio
async def test_recipes_api_emits_dual_marimo_labs_and_redacted_errors(app_context_factory) -> None:
    """Wire Contract #6: /api/v1/recipes + /api/v1/recipes/compile emit /marimo/lora & /marimo/diffusion & redacted MARIMO_* errors."""
    async with app_context_factory() as ctx:
        resp = await ctx.client.get("/api/v1/recipes")
        assert resp.status_code == 200
        items = resp.json().get("items") or resp.json().get("recipes") or []
        marimo_items = [it for it in items if it.get("port_key") == "marimo"]
        assert len(marimo_items) >= 1, f"Expected Marimo lab recipe, got: {[i.get('id') for i in items]}"
        for it in marimo_items:
            assert it.get("requires_gpu") is False
            assert it.get("simulated") is True
            assert str(it.get("proxy_path") or "").startswith("/marimo/")
            assert "marimo edit" not in json.dumps(it).lower()
            assert "18781" not in json.dumps(it)

        # Verify POST /api/v1/recipes/compile routes LoRA -> /marimo/lora/?... and Diffusion -> /marimo/diffusion/?...
        r_lora = await ctx.client.post(
            "/api/v1/recipes/compile",
            json={
                "spec": {
                    "task_type": "lora_finetune",
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "quant": "bf16",
                    "lora_rank": 64,
                    "lora_alpha": 128,
                    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                    "seq_len": 4096,
                    "batch_size": 2,
                }
            },
        )
        assert r_lora.status_code == 200, r_lora.text
        mq_lora = r_lora.json().get("marimo_query", "")
        assert mq_lora.startswith("/marimo/lora/?"), f"Expected /marimo/lora/?..., got {mq_lora!r}"
        assert "target_modules=" in mq_lora

        r_diff = await ctx.client.post(
            "/api/v1/recipes/compile",
            json={
                "spec": {
                    "task_type": "diffusion_video",
                    "model_id": "Wan2.1-T2V-14B",
                    "diffusion_family": "video",
                    "diffusion_width": 1024,
                    "diffusion_height": 576,
                    "diffusion_frames": 97,
                    "diffusion_steps": 20,
                    "diffusion_cfg": 7.0,
                }
            },
        )
        assert r_diff.status_code == 200, r_diff.text
        mq_diff = r_diff.json().get("marimo_query", "")
        assert mq_diff.startswith("/marimo/diffusion/?"), f"Expected /marimo/diffusion/?..., got {mq_diff!r}"
        assert "diffusion_family=video" in mq_diff and "frames=97" in mq_diff
        assert r_diff.json()["comfyui_preset"]["latent_shape"] == [1, 16, 13, 72, 128]

        # P1-07: Real HTTP compile for Wan2.1 preserves wan21 identity & temporal_ratio=4 -> 25 latent frames
        r_wan = await ctx.client.post(
            "/api/v1/recipes/compile",
            json={
                "spec": {
                    "task_type": "diffusion_video",
                    "model_id": "Wan-AI/Wan2.1-T2V-14B",
                    "diffusion_family": "wan21",
                    "diffusion_width": 1024,
                    "diffusion_height": 576,
                    "diffusion_frames": 97,
                    "diffusion_steps": 24,
                    "diffusion_cfg": 7.0,
                }
            },
        )
        assert r_wan.status_code == 200, r_wan.text
        assert r_wan.json()["comfyui_preset"]["diffusion_family"] == "wan21"
        assert r_wan.json()["comfyui_preset"]["latent_shape"] == [1, 16, 25, 72, 128]
        mq_wan = r_wan.json().get("marimo_query", "")
        assert "diffusion_family=wan21" in mq_wan and "frames=97" in mq_wan

        # Verify non-mock offline launch returns redacted MARIMO_* error code without port/command leak
        ctx.state.provider.is_mock = False  # type: ignore[attr-defined]
        async def _offline_probe(_port_key: str) -> bool:
            ctx.state.tunnels.last_marimo_error_code = "MARIMO_OFFLINE"
            return False

        orig_probe = ctx.state.tunnels.probe_tool_port
        ctx.state.tunnels.probe_tool_port = _offline_probe  # type: ignore[method-assign]
        try:
            res = await ctx.state.recipes.launch_recipe(marimo_items[0]["id"], owner="local")
        finally:
            ctx.state.provider.is_mock = True  # type: ignore[attr-defined]
            ctx.state.tunnels.probe_tool_port = orig_probe  # type: ignore[method-assign]
        assert res["ok"] is False
        assert res["error_code"] == "MARIMO_OFFLINE"
        assert "marimo edit" not in str(res.get("error", "")).lower()
        assert "18781" not in str(res.get("error", ""))


@pytest.mark.asyncio
async def test_marimo_cookie_first_theme_lang_priority_across_head_http_ws_and_proxy() -> None:
    """P1-04: Unified Cookie-first > Query > Default across html_head.html, /marimo/, HTTP, WS & FastAPI proxy."""
    from urllib.parse import parse_qs

    from colab_easy2use.proxy.http import inject_marimo_ui_prefs_query

    # 1) html_head.html MUST evaluate cTheme before qTheme
    head_text = (NOTEBOOKS_DIR / "html_head.html").read_text(encoding="utf-8")
    resolved_idx = head_text.index("var resolved =")
    snippet = head_text[resolved_idx : resolved_idx + 240]
    assert snippet.index("cTheme") < snippet.index("qTheme"), (
        f"Expected Cookie-first cTheme before qTheme in html_head.html, got:\n{snippet}"
    )

    # 2) FastAPI proxy query helper keeps raw cookies isolated while resolving Cookie-first ui_theme/ui_lang
    q_conflict = inject_marimo_ui_prefs_query(
        "session_id=abc&ui_theme=light&ui_lang=en",
        {"colab_theme": "dark", "colab_lang": "zh"},
    )
    parsed_c = parse_qs(q_conflict)
    assert parsed_c == {"session_id": ["abc"], "ui_theme": ["dark"], "ui_lang": ["zh"]}
    q_missing = inject_marimo_ui_prefs_query("", {"colab_theme": "dark", "colab_lang": "zh"})
    assert parse_qs(q_missing) == {"ui_theme": ["dark"], "ui_lang": ["zh"]}
    q_fallback = inject_marimo_ui_prefs_query("ui_theme=dark&ui_lang=zh", {})
    assert parse_qs(q_fallback) == {"ui_theme": ["dark"], "ui_lang": ["zh"]}

    # 3) MarimoLabSecurityMiddleware resolves Cookie-first on /marimo/, HTTP /marimo/lora/ & WS /marimo/diffusion/ws
    #    while continuing to scrub ALL raw cookies!
    fake_mo = _FakeMarimoModule()
    asgi = marimo_asgi.create_marimo_asgi_app(
        allowed_origins=("https://lab.example.test",),
        marimo_module=fake_mo,
    )
    # (a) /marimo/ index with conflicting query -> cookie wins (dark + zh)
    st_idx, _, body_idx = await _run_asgi_http(
        asgi,
        path="/marimo/",
        query_string=b"ui_theme=light&ui_lang=en",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"cookie", b"colab_theme=dark; colab_lang=zh"),
        ],
    )
    assert st_idx == 200
    idx_html = body_idx.decode("utf-8")
    assert 'data-theme="dark"' in idx_html and 'lang="zh-CN"' in idx_html

    # (b) HTTP /marimo/lora/ with conflicting query -> cookie wins & cookie header scrubbed
    st_h, _, body_h = await _run_asgi_http(
        asgi,
        path="/marimo/lora/",
        query_string=b"model=7b&ui_theme=light&ui_lang=en",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
            (b"cookie", b"colab_theme=dark; colab_lang=zh; colab_easy2use_session=secret"),
        ],
    )
    assert st_h == 200
    payload_h = json.loads(body_h.decode("utf-8"))
    assert payload_h["cookie_header"] is None
    assert parse_qs(payload_h["query_string"]) == {
        "model": ["7b"],
        "ui_theme": ["dark"],
        "ui_lang": ["zh"],
    }

    # (c) HTTP /marimo/lora/ with missing query -> cookie injected
    st_m, _, body_m = await _run_asgi_http(
        asgi,
        path="/marimo/lora/",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
            (b"cookie", b"colab_theme=dark; colab_lang=zh"),
        ],
    )
    assert st_m == 200
    assert parse_qs(json.loads(body_m.decode("utf-8"))["query_string"]) == {
        "ui_theme": ["dark"],
        "ui_lang": ["zh"],
    }

    # (d) WS /marimo/diffusion/ws with conflicting nested `query_params` (Marimo 0.26.1 wire format)
    #     -> cookie wins in BOTH outer query AND nested `query_params`, cookie header scrubbed, AND
    #     both real notebook parsers (`01_lora_and_gpu_lab.py` & `02_diffusion_and_quant_lab.py`) resolve dark/zh!
    from test_marimo_math_parity import _load_notebook_helpers  # type: ignore[import-not-found]

    lora_helpers = _load_notebook_helpers("01_lora_and_gpu_lab.py")
    diff_helpers = _load_notebook_helpers("02_diffusion_and_quant_lab.py")

    ws_msgs = await _run_asgi_ws(
        asgi,
        path="/marimo/diffusion/ws",
        query_string=b"session_id=abc&query_params=model%3D7b%26diffusion_family%3Dwan21%26ui_theme%3Dlight%26ui_lang%3Den",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
            (b"cookie", b"colab_theme=dark; colab_lang=zh; session=secret"),
        ],
    )
    assert ws_msgs[0]["type"] == "websocket.accept"
    ws_payload = json.loads(ws_msgs[1]["text"])
    ws_outer = parse_qs(ws_payload["query_string"])
    assert ws_outer["session_id"] == ["abc"]
    assert ws_outer["ui_theme"] == ["dark"]
    assert ws_outer["ui_lang"] == ["zh"]
    ws_nested = parse_qs(ws_outer["query_params"][0])
    assert ws_nested == {
        "model": ["7b"],
        "diffusion_family": ["wan21"],
        "ui_theme": ["dark"],
        "ui_lang": ["zh"],
    }
    assert all(k.lower() != b"cookie" for k, _ in fake_mo.last_builder.received_scopes[-1]["headers"])
    assert lora_helpers["parse_lora_query_params"](ws_nested)["ui_theme"] == "dark"
    assert lora_helpers["parse_lora_query_params"](ws_nested)["ui_lang"] == "zh"
    assert lora_helpers["parse_lora_query_params"](ws_nested)["preset_code"] == "7b"
    assert diff_helpers["parse_diffusion_query_params"](ws_nested)["ui_theme"] == "dark"
    assert diff_helpers["parse_diffusion_query_params"](ws_nested)["ui_lang"] == "zh"
    assert diff_helpers["parse_diffusion_query_params"](ws_nested)["family"] == "wan21"

    # (d2) WS with NO `query_params` at all + cookies -> nested `query_params` injected for Marimo 0.26.1
    ws_msgs_empty = await _run_asgi_ws(
        asgi,
        path="/marimo/lora/ws",
        query_string=b"session_id=xyz",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
            (b"cookie", b"colab_theme=dark; colab_lang=zh"),
        ],
    )
    ws_empty_nested = parse_qs(parse_qs(json.loads(ws_msgs_empty[1]["text"])["query_string"])["query_params"][0])
    assert ws_empty_nested == {"ui_theme": ["dark"], "ui_lang": ["zh"]}
    assert lora_helpers["parse_lora_query_params"](ws_empty_nested)["ui_theme"] == "dark"
    assert lora_helpers["parse_lora_query_params"](ws_empty_nested)["ui_lang"] == "zh"

    # (d3) FastAPI proxy helper mirrors nested `query_params` sync with Cookie-first override
    q_proxy_ws = inject_marimo_ui_prefs_query(
        "session_id=abc&query_params=model%3D7b%26ui_theme%3Dlight%26ui_lang%3Den",
        {"colab_theme": "dark", "colab_lang": "zh"},
        include_nested_query_params=True,
    )
    pq_outer = parse_qs(q_proxy_ws)
    assert pq_outer["ui_theme"] == ["dark"] and pq_outer["ui_lang"] == ["zh"]
    assert parse_qs(pq_outer["query_params"][0]) == {
        "model": ["7b"],
        "ui_theme": ["dark"],
        "ui_lang": ["zh"],
    }

    # (d4) No cookie + nested `query_params` -> preserves nested dark/zh
    ws_msgs_nc = await _run_asgi_ws(
        asgi,
        path="/marimo/diffusion/ws",
        query_string=b"session_id=nc1&query_params=ui_theme%3Ddark%26ui_lang%3Dzh",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
        ],
    )
    nc_nested = parse_qs(parse_qs(json.loads(ws_msgs_nc[1]["text"])["query_string"])["query_params"][0])
    assert nc_nested == {"ui_theme": ["dark"], "ui_lang": ["zh"]}
    assert diff_helpers["parse_diffusion_query_params"](nc_nested)["ui_theme"] == "dark"
    assert diff_helpers["parse_diffusion_query_params"](nc_nested)["ui_lang"] == "zh"

    # (e) No cookie + query -> query preserved
    st_q, _, body_q = await _run_asgi_http(
        asgi,
        path="/marimo/lora/",
        query_string=b"ui_theme=dark&ui_lang=zh",
        headers=[
            (b"host", b"127.0.0.1:18781"),
            (b"origin", b"https://lab.example.test"),
        ],
    )
    assert st_q == 200
    assert parse_qs(json.loads(body_q.decode("utf-8"))["query_string"]) == {
        "ui_theme": ["dark"],
        "ui_lang": ["zh"],
    }

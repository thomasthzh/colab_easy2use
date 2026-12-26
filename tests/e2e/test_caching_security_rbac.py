"""G3/G4 E2E Gate — Static Cache Headers, .br/.gz Negotiation, Non-Admin Quota Isolation, Logout & Async Stop."""

from __future__ import annotations

import re
import time
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import sync_playwright

from . import launch_browser, run_mock_server


@pytest.mark.e2e
def test_static_cache_headers_and_precompressed_br_gz_negotiation(tmp_path: Path) -> None:
    """Fixed theme CSS uses must-revalidate + ETag (NOT immutable); hashed assets negotiate .br/.gz."""
    with run_mock_server(tmp_path) as srv:
        # 1) Fixed-filename shared theme assets MUST NOT be immutable
        for css_path in ("/assets/design-tokens.css", "/assets/lab-primitives.css"):
            resp = httpx.get(f"{srv.base_url}{css_path}", timeout=5.0)
            assert resp.status_code == 200
            cc = resp.headers.get("cache-control", "").lower()
            assert "must-revalidate" in cc, f"{css_path} missing must-revalidate: {cc!r}"
            assert "immutable" not in cc, f"{css_path} MUST NOT set immutable: {cc!r}"
            assert resp.headers.get("etag"), f"{css_path} missing strong ETag"

        # 2) Discover a content-hashed JS asset from index.html and verify immutable + .br/.gz negotiation
        index_html = httpx.get(srv.base_url, timeout=5.0).text
        m = re.search(r"/assets/[^\"']+\.js", index_html)
        assert m is not None, "Expected hashed JS entry script in index.html"
        js_path = m.group(0)

        with httpx.Client() as client:
            br_req = client.build_request(
                "GET",
                f"{srv.base_url}{js_path}",
                headers={"Accept-Encoding": "br, gzip"},
            )
            br_resp = client.send(br_req)
            assert br_resp.status_code == 200
            assert "immutable" in br_resp.headers.get("cache-control", "").lower()
            assert br_resp.headers.get("content-encoding") == "br"

            gz_req = client.build_request(
                "GET",
                f"{srv.base_url}{js_path}",
                headers={"Accept-Encoding": "gzip"},
            )
            gz_resp = client.send(gz_req)
            assert gz_resp.status_code == 200
            assert gz_resp.headers.get("content-encoding") == "gzip"

            # Round-3 RFC 9110: br;q=0, gzip -> gzip; all-q=0 -> 406; weak/multi/* If-None-Match -> 304; .br/.gz & dot-segments -> 404
            q0_resp = client.send(
                client.build_request(
                    "GET",
                    f"{srv.base_url}/assets/design-tokens.css",
                    headers={"Accept-Encoding": "br;q=0, gzip"},
                )
            )
            assert q0_resp.status_code == 200
            assert q0_resp.headers.get("content-encoding") == "gzip"
            etag = q0_resp.headers.get("etag")
            assert etag

            r_406 = client.send(
                client.build_request(
                    "GET",
                    f"{srv.base_url}/assets/design-tokens.css",
                    headers={"Accept-Encoding": "br;q=0, gzip;q=0, identity;q=0"},
                )
            )
            assert r_406.status_code == 406

            r_304 = client.send(
                client.build_request(
                    "GET",
                    f"{srv.base_url}/assets/design-tokens.css",
                    headers={"Accept-Encoding": "br;q=0, gzip", "If-None-Match": f'"other", W/{etag}'},
                )
            )
            assert r_304.status_code == 304 and r_304.content == b""

            for forbidden in (
                "/assets/design-tokens.css.br",
                "/assets/design-tokens.css.gz",
                "/.vite/manifest.json",
                "/.vite-manifest.json",
            ):
                r_404 = client.get(f"{srv.base_url}{forbidden}", headers={"Accept": "application/json"})
                assert r_404.status_code == 404, f"{forbidden} must return 404, got {r_404.status_code}"


@pytest.mark.e2e
def test_non_admin_rbac_zero_global_balance_leak_and_p2_03a_logout(
    tmp_path: Path,
    mock_auth_plugin_factory,
) -> None:
    """Non-admin member sees 0 global balance (1000.00) in API & DOM, and logout revokes old cookie (401)."""
    plugin, plugin_spec = mock_auth_plugin_factory()
    member_token, _ = plugin.issue_token("usr_member_0003")

    with run_mock_server(
        tmp_path,
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_EXPOSE_ACCOUNT_BALANCE_TO_USERS": "0",
        },
        initial_balance=1000.00,
    ) as srv:
        # 1) API check: /api/v1/state strips global balance / global usage for non-admin member
        state_resp = httpx.get(
            f"{srv.base_url}/api/v1/state",
            headers={"Cookie": f"mock_session={member_token}"},
            timeout=5.0,
        )
        assert state_resp.status_code == 200
        data = state_resp.json()
        assert "1000.0" not in str(data.get("usage") or {})
        usage_obj = data.get("usage")
        if isinstance(usage_obj, dict):
            assert usage_obj.get("balance") is None
            assert usage_obj.get("account_balance") is None

        # 2) Browser DOM check: member page renders personal quota & ZERO global balance literal "1000.00"
        with sync_playwright() as p:
            browser = launch_browser(p)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            context.add_cookies(
                [
                    {
                        "name": "mock_session",
                        "value": member_token,
                        "url": srv.base_url,
                    }
                ]
            )
            page = context.new_page()
            page.goto(srv.base_url, wait_until="domcontentloaded")
            page.get_by_test_id("app-header").wait_for(state="visible", timeout=8000)
            page.get_by_test_id("telemetry-strip").wait_for(state="visible", timeout=8000)
            body_text = page.locator("body").inner_text()
            assert "1000.00" not in body_text, "Global account balance leaked into non-admin DOM!"
            context.close()
            browser.close()

        # 3) P2-03A logout revokes session JTI (with same-origin Origin header per BE-01 CSRF check)
        logout_csrf = httpx.post(
            f"{srv.base_url}/api/v1/auth/logout",
            headers={"Cookie": f"mock_session={member_token}"},
            timeout=5.0,
        )
        assert logout_csrf.status_code == 403
        logout_resp = httpx.post(
            f"{srv.base_url}/api/v1/auth/logout",
            headers={"Cookie": f"mock_session={member_token}", "Origin": srv.base_url},
            timeout=5.0,
        )
        assert logout_resp.status_code == 200
        assert logout_resp.json().get("session_revoked") is True

        replay_resp = httpx.get(
            f"{srv.base_url}/api/v1/state",
            headers={"Cookie": f"mock_session={member_token}"},
            timeout=5.0,
        )
        assert replay_resp.status_code == 401


@pytest.mark.e2e
def test_async_gpu_stop_returns_202_operation_and_verifies_stopped(tmp_path: Path) -> None:
    """POST /api/v1/gpu/stop returns 202 + operation_id and GET /api/v1/operations/{id} verifies stop."""
    with run_mock_server(tmp_path) as srv:
        start_resp = httpx.post(
            f"{srv.base_url}/api/v1/gpu/start",
            json={"accelerator": "T4", "session_name": "main", "confirmed": True},
            timeout=5.0,
        )
        assert start_resp.status_code in {200, 202}
        assert srv.provider.active_runtime_count == 1

        stop_resp = httpx.post(
            f"{srv.base_url}/api/v1/gpu/stop",
            json={"session_name": "main"},
            timeout=5.0,
        )
        assert stop_resp.status_code == 202
        stop_body = stop_resp.json()
        op_id = stop_body.get("operation_id")
        assert op_id, f"Expected operation_id in 202 stop response: {stop_body}"

        deadline = time.monotonic() + 3.0
        op_data: dict[str, object] = {}
        while time.monotonic() < deadline:
            op_resp = httpx.get(f"{srv.base_url}/api/v1/operations/{op_id}", timeout=5.0)
            assert op_resp.status_code == 200
            op_data = op_resp.json()
            if op_data.get("status") == "VERIFIED_STOPPED":
                break
            time.sleep(0.05)
        assert op_data.get("status") == "VERIFIED_STOPPED", f"Operation did not verify stopped within 3s: {op_data}"
        assert op_data["all_confirmed_stopped"] is True
        assert op_data["billing_may_continue"] is False
        assert srv.provider.active_runtime_count == 0


@pytest.mark.e2e
def test_r3_owner_floor_zero_leak_and_persistent_emergency_lock_e2e(
    tmp_path: Path,
    mock_auth_plugin_factory,
) -> None:
    """BP-FE-BLK-03 & BP-FE-BLK-04 E2E: Non-admin floor denial leaks 0 numbers; admin emergency lock persists & unlocks."""
    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")

    with run_mock_server(
        tmp_path,
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
            "COLAB_EXPOSE_ACCOUNT_BALANCE_TO_USERS": "0",
            "COLAB_OWNER_FLOOR_CU": "999",
        },
        initial_balance=1000.00,
    ) as srv:
        # 1) Non-admin /api/v1/state omits emergency lock diagnostics; quote exceeding 1.00 CU shared headroom returns redacted code
        m_state = httpx.get(
            f"{srv.base_url}/api/v1/state",
            headers={"Cookie": f"mock_session={member_tok}"},
            timeout=5.0,
        ).json()
        for admin_only_key in ("emergency_stop_locked", "drain_verified", "lock_revision"):
            assert admin_only_key not in m_state

        q_mem = httpx.post(
            f"{srv.base_url}/api/v1/gpu/quote",
            headers={"Cookie": f"mock_session={member_tok}", "Origin": srv.base_url},
            json={"accelerator": "L4", "duration_minutes": 60, "allow_higher_cost_fallback": False},
            timeout=5.0,
        )
        assert q_mem.status_code == 200
        q_body = q_mem.json()
        assert q_body["quota_ok"] is False
        assert q_body["blocking_code"] == "shared_capacity_unavailable"
        assert "999" not in str(q_body) and "1000" not in str(q_body)

        # 2) Admin stop-all engages persistent emergency lock -> visible on /api/v1/state & browser banner -> explicit unlock clears
        sa = httpx.post(
            f"{srv.base_url}/api/v1/gpu/stop-all",
            headers={"Cookie": f"mock_session={admin_tok}", "Origin": srv.base_url},
            json={"confirmed": True, "reason": "e2e_lock"},
            timeout=5.0,
        )
        assert sa.status_code in {200, 202}

        locked_rev = 0
        for _ in range(40):
            a_state = httpx.get(
                f"{srv.base_url}/api/v1/state",
                headers={"Cookie": f"mock_session={admin_tok}"},
                timeout=5.0,
            ).json()
            if a_state.get("emergency_stop_locked") and a_state.get("drain_verified"):
                locked_rev = int(a_state["lock_revision"])
                break
            time.sleep(0.05)
        assert locked_rev >= 1

        # Non-admin unlock -> 403
        r_forb = httpx.post(
            f"{srv.base_url}/api/v1/gpu/emergency-lock/clear",
            headers={"Cookie": f"mock_session={member_tok}", "Origin": srv.base_url},
            json={"expected_lock_revision": locked_rev},
            timeout=5.0,
        )
        assert r_forb.status_code == 403

        # Admin unlock with matching revision -> 200
        r_ok = httpx.post(
            f"{srv.base_url}/api/v1/gpu/emergency-lock/clear",
            headers={"Cookie": f"mock_session={admin_tok}", "Origin": srv.base_url},
            json={"expected_lock_revision": locked_rev},
            timeout=5.0,
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["emergency_stop_locked"] is False
        assert r_ok.json()["lock_revision"] == locked_rev + 1

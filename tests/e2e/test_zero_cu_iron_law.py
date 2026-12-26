"""G3/G4 E2E Gate — 0-CU Iron Law: browsing, all 4 Learn tabs, CommandPalette Enter & /recipes/compile allocate 0 GPUs."""

from __future__ import annotations

import re
from pathlib import Path

import httpx
import pytest
from playwright.sync_api import sync_playwright

from . import launch_browser, run_mock_server

_LEAKED_I18N_KEY_RE = re.compile(
    r"\b(?:vram|lora|diff|dataset|queue|admin|cockpit|tools|analytics|header|dock|modal)[A-Z][a-zA-Z0-9]{2,}\b"
)


@pytest.mark.e2e
def test_zero_cu_iron_law_across_cockpit_learn_palette_and_compile(tmp_path: Path) -> None:
    """Strictly 0 POST /api/v1/gpu/start requests and 0 mock allocations across all 0-CU flows."""
    with run_mock_server(tmp_path) as srv:
        gpu_start_posts: list[str] = []
        console_errors: list[str] = []

        with sync_playwright() as p:
            browser = launch_browser(p)
            context = browser.new_context(viewport={"width": 1440, "height": 900})
            page = context.new_page()

            page.on(
                "request",
                lambda req: gpu_start_posts.append(req.url)
                if req.method == "POST" and "/api/v1/gpu/start" in req.url
                else None,
            )
            page.on(
                "pageerror",
                lambda err: console_errors.append(f"pageerror: {err}"),
            )
            page.on(
                "console",
                lambda msg: console_errors.append(f"console.error: {msg.text}")
                if msg.type == "error"
                else None,
            )
            compile_responses: list[dict[str, object]] = []
            page.on(
                "response",
                lambda resp: compile_responses.append(
                    {"status": resp.status, "body": resp.json() if resp.status == 200 else {}}
                )
                if resp.request.method == "POST" and "/api/v1/recipes/compile" in resp.url
                else None,
            )

            # 1) Load Cockpit `/` — assert 1000.00 mock balance actually renders with 0 GPU starts
            page.goto(srv.base_url, wait_until="domcontentloaded")
            page.get_by_test_id("app-header").wait_for(state="visible", timeout=8000)
            page.get_by_test_id("gpu-selector-panel").wait_for(state="visible", timeout=8000)
            page.locator("body").get_by_text(re.compile(r"1,?000\.00")).first.wait_for(state="visible", timeout=8000)
            assert re.search(r"1,?000\.00", page.locator("body").inner_text())
            assert srv.provider.allocate_call_count == 0

            # 2) Navigate to 0-CU Learning Studio `/learn` and exercise all 4 tabs
            page.get_by_test_id("nav-learn").click()
            page.get_by_test_id("learn-view").wait_for(state="visible", timeout=8000)
            tabs = page.locator('[role="tablist"] [role="tab"]')
            assert tabs.count() == 4
            for idx in range(4):
                tab = tabs.nth(idx)
                tab.click()
                tab.wait_for(state="visible", timeout=5000)
                page.wait_for_timeout(160)
                assert tab.get_attribute("aria-selected") == "true"
                leaks = _LEAKED_I18N_KEY_RE.findall(page.locator("body").inner_text())
                assert not leaks, f"Leaked i18n key(s) in Learn tab {idx}: {sorted(set(leaks))}"
            assert srv.provider.allocate_call_count == 0

            # 3) Visit /tools, /queue, /analytics — strictly 0 CU & zero leaked i18n keys
            for nav_tid in ("nav-tools", "nav-queue", "nav-analytics"):
                page.get_by_test_id(nav_tid).click()
                page.wait_for_timeout(180)
                leaks = _LEAKED_I18N_KEY_RE.findall(page.locator("body").inner_text())
                assert not leaks, f"Leaked i18n key(s) on {nav_tid}: {sorted(set(leaks))}"
            assert srv.provider.allocate_call_count == 0

            # 4) Open CommandPalette (Ctrl+K) and press Enter on default action -> MUST NOT start GPU
            page.keyboard.press("Control+k")
            page.get_by_test_id("command-palette").wait_for(state="visible", timeout=5000)
            page.keyboard.press("Enter")
            page.get_by_test_id("command-palette").wait_for(state="hidden", timeout=5000)

            # 5) Open CommandPalette, search "learn", press Enter -> navigates without starting GPU
            page.keyboard.press("Control+k")
            palette_input = page.get_by_test_id("command-palette-input")
            palette_input.wait_for(state="visible", timeout=5000)
            palette_input.fill("learn")
            page.keyboard.press("Enter")
            page.get_by_test_id("command-palette").wait_for(state="hidden", timeout=5000)
            page.get_by_test_id("learn-view").wait_for(state="visible", timeout=8000)

            # 6) Real-UI Compile to Queue click in LearnView MUST fire /api/v1/recipes/compile with 0 CU
            tabs = page.locator('[role="tablist"] [role="tab"]')
            tabs.nth(0).click()
            page.locator('[data-testid="lora-lab-tab"]').wait_for(state="visible", timeout=5000)
            compile_btn = page.locator(
                '[data-testid="lora-lab-tab"] button:has-text("编译至队列"), '
                '[data-testid="lora-lab-tab"] button:has-text("Compile to Queue")'
            ).first
            compile_btn.wait_for(state="visible", timeout=5000)
            with page.expect_response(
                lambda r: r.request.method == "POST" and "/api/v1/recipes/compile" in r.url,
                timeout=10000,
            ) as comp_info:
                compile_btn.click()
            comp_resp = comp_info.value
            assert comp_resp.status == 200, f"UI compile failed: HTTP {comp_resp.status}"
            body = comp_resp.json()
            assert body.get("zero_cu_verified") is True
            page.get_by_test_id("queue-create-job-btn").wait_for(state="visible", timeout=8000)

            context.close()
            browser.close()

        assert compile_responses, "Expected real browser UI click to trigger POST /api/v1/recipes/compile"
        assert gpu_start_posts == [], f"Unexpected GPU start POSTs during 0-CU flows: {gpu_start_posts}"
        assert srv.provider.allocate_call_count == 0
        assert srv.provider.active_runtime_count == 0
        assert console_errors == [], f"Uncaught page/console errors: {console_errors}"

"""G3/G4 E2E Gate — Geometry, 0px Overflow, Mobile 112/156px Shell, 2-Tap Stop, Zero-FOUC Theme & WCAG 2.2 Contrast."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from . import launch_browser, run_mock_server

# Detects leaked camelCase i18n keys (e.g. `vramLoraRank`) without flagging legitimate product terms.
_LEAKED_I18N_KEY_RE = re.compile(
    r"\b(?:vram|lora|diff|dataset|queue|admin|cockpit|tools|analytics|header|dock|modal|stop|start)[A-Z][a-zA-Z0-9]{2,}\b"
)


def _parse_rgb(css_color: str) -> tuple[int, int, int]:
    m = re.search(r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", css_color)
    assert m is not None, f"Unable to parse CSS rgb color: {css_color!r}"
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _parse_rgba(css_color: str) -> tuple[float, float, float, float]:
    m = re.search(
        r"rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)(?:\s*,\s*([0-9.]+))?\s*\)",
        css_color,
    )
    assert m is not None, f"Unable to parse CSS rgba color: {css_color!r}"
    return (
        float(m.group(1)),
        float(m.group(2)),
        float(m.group(3)),
        float(m.group(4)) if m.group(4) is not None else 1.0,
    )


def _composite_over_rgb(
    fg_rgba: tuple[float, float, float, float], bg_rgb: tuple[int, int, int]
) -> tuple[int, int, int]:
    fr, fg, fb, a = fg_rgba
    br, bg, bb = bg_rgb
    return (
        round(fr * a + br * (1.0 - a)),
        round(fg * a + bg * (1.0 - a)),
        round(fb * a + bb * (1.0 - a)),
    )


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def _lin(ch: int) -> float:
        s = ch / 255.0
        return s / 12.92 if s <= 0.03928 else math.pow((s + 0.055) / 1.055, 2.4)

    r, g, b = rgb
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    l1 = _relative_luminance(fg)
    l2 = _relative_luminance(bg)
    hi, lo = (l1, l2) if l1 >= l2 else (l2, l1)
    return (hi + 0.05) / (lo + 0.05)


def _assert_no_leaked_i18n_keys(page, route_label: str) -> None:
    text = page.locator("body").inner_text()
    leaks = _LEAKED_I18N_KEY_RE.findall(text)
    assert not leaks, f"[{route_label}] Leaked camelCase i18n key(s) in DOM: {sorted(set(leaks))}"


@pytest.mark.e2e
def test_desktop_mobile_matrix_geometry_theme_fouc_and_wcag_contrast(
    tmp_path: Path,
    mock_auth_plugin_factory,
) -> None:
    """Verify desktop (1440x900, 1280x800) & mobile (390x844, 360x800) x dark/light x zh/en gates with can_logout=true."""
    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")

    matrix = [
        ("desktop-1440-dark-zh", 1440, 900, "dark", "zh", False),
        ("desktop-1280-light-en", 1280, 720, "light", "en", False),
        ("mobile-320-light-zh", 320, 568, "light", "zh", True),
        ("mobile-360-light-en", 360, 800, "light", "en", True),
        ("mobile-390-dark-zh", 390, 844, "dark", "zh", True),
        ("mobile-430-dark-en", 430, 932, "dark", "en", True),
        ("landscape-844-light-zh", 844, 390, "light", "zh", False),
    ]

    with run_mock_server(
        tmp_path,
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        },
    ) as srv:
        with sync_playwright() as p:
            browser = launch_browser(p)

            # 0) Fresh browser context with NO localStorage & NO colab_theme cookie MUST land on Light (#F5F5F3) with zero FOUC
            ctx_default = browser.new_context(viewport={"width": 1440, "height": 900})
            ctx_default.add_cookies([{"name": "mock_session", "value": admin_tok, "url": srv.base_url}])
            pg_default = ctx_default.new_page()
            pg_default.goto(srv.base_url, wait_until="domcontentloaded")
            early_theme = pg_default.evaluate(
                """() => ({
                    dataTheme: document.documentElement.getAttribute('data-theme'),
                    hasLight: document.documentElement.classList.contains('light'),
                    hasDark: document.documentElement.classList.contains('dark'),
                    bodyBg: getComputedStyle(document.body).backgroundColor,
                })"""
            )
            assert early_theme["dataTheme"] == "light", f"[default-light] Expected data-theme=light, got {early_theme}"
            assert early_theme["hasLight"] and not early_theme["hasDark"], f"[default-light] Expected .light class: {early_theme}"
            assert early_theme["bodyBg"] == "rgb(245, 245, 243)", (
                f"[default-light] Expected immediate rgb(245, 245, 243) zero-FOUC canvas, got {early_theme['bodyBg']}"
            )
            pg_default.get_by_test_id("app-header").wait_for(state="visible", timeout=8000)
            pg_default.get_by_test_id("gpu-selector-panel").wait_for(state="visible", timeout=8000)
            settled_bg = pg_default.evaluate("() => getComputedStyle(document.body).backgroundColor")
            assert settled_bg == "rgb(245, 245, 243)", f"[default-light] Expected settled rgb(245, 245, 243), got {settled_bg}"
            ctx_default.close()

            for label, width, height, theme, lang, is_mobile in matrix:
                context = browser.new_context(viewport={"width": width, "height": height})
                context.add_cookies([{"name": "mock_session", "value": admin_tok, "url": srv.base_url}])
                context.add_init_script(
                    f"""
                    localStorage.setItem('colab_theme', '{theme}');
                    localStorage.setItem('colab_lang', '{lang}');
                    document.cookie = 'colab_theme={theme}; path=/';
                    document.cookie = 'colab_lang={lang}; path=/';
                    """
                )
                page = context.new_page()
                page.goto(srv.base_url, wait_until="domcontentloaded")
                page.get_by_test_id("app-header").wait_for(state="visible", timeout=8000)
                page.get_by_test_id("gpu-selector-panel").wait_for(state="visible", timeout=8000)

                # 1) Exact Dark/Light body canvas bg (zero FOUC)
                expected_bg = "rgb(9, 10, 11)" if theme == "dark" else "rgb(245, 245, 243)"
                body_bg = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
                assert body_bg == expected_bg, f"[{label}] Expected {expected_bg}, got {body_bg}"

                # 2) Zero horizontal overflow & zero clipped header/dock controls
                overflow_px = page.evaluate(
                    "() => document.documentElement.scrollWidth - window.innerWidth"
                )
                assert overflow_px <= 0, f"[{label}] Horizontal overflow detected: {overflow_px}px"

                clipped = page.evaluate(
                    """() => {
                        const out = [];
                        for (const el of document.querySelectorAll('header button, header a, [data-testid="bottom-dock"] button')) {
                            const cs = getComputedStyle(el);
                            if (cs.display === 'none' || cs.visibility === 'hidden') continue;
                            const r = el.getBoundingClientRect();
                            if (r.width === 0 || r.height === 0) continue;
                            if (r.left < -0.5 || r.right > window.innerWidth + 0.5) {
                                out.push({ id: el.getAttribute('data-testid') || el.textContent?.trim(), left: r.left, right: r.right, vw: window.innerWidth });
                            }
                        }
                        return out;
                    }"""
                )
                assert clipped == [], f"[{label}] Clipped visible controls outside viewport: {clipped}"

                # 3) Programmatic WCAG 2.2 contrast audit on worst-case --bg-subtle
                tokens = page.evaluate(
                    """() => {
                        const probe = (varName, prop) => {
                            const el = document.createElement('div');
                            el.style[prop] = `var(${varName})`;
                            document.body.appendChild(el);
                            const v = getComputedStyle(el)[prop];
                            el.remove();
                            return v;
                        };
                        return {
                            bgSubtle: probe('--bg-subtle', 'backgroundColor'),
                            textPrimary: probe('--text-primary', 'color'),
                            textMuted: probe('--text-muted', 'color'),
                            borderControl: probe('--border-control', 'borderTopColor'),
                            inkLive: probe('--ink-live', 'color'),
                            inkActive: probe('--ink-active', 'color'),
                            inkDanger: probe('--ink-danger', 'color'),
                            sigLiveSoft: probe('--sig-live-soft', 'backgroundColor'),
                            sigActiveSoft: probe('--sig-active-soft', 'backgroundColor'),
                            sigDangerSoft: probe('--sig-danger-soft', 'backgroundColor'),
                        };
                    }"""
                )
                bg_subtle = _parse_rgb(tokens["bgSubtle"])
                assert _contrast_ratio(_parse_rgb(tokens["textPrimary"]), bg_subtle) >= 7.0
                assert _contrast_ratio(_parse_rgb(tokens["textMuted"]), bg_subtle) >= 4.5
                assert _contrast_ratio(_parse_rgb(tokens["borderControl"]), bg_subtle) >= 3.5

                # P1-20[QA]: Computed --ink-{live,active,danger} contrast over composited badge fills on --bg-subtle
                live_bg = _composite_over_rgb(_parse_rgba(tokens["sigLiveSoft"]), bg_subtle)
                active_bg = _composite_over_rgb(_parse_rgba(tokens["sigActiveSoft"]), bg_subtle)
                danger_bg = _composite_over_rgb(_parse_rgba(tokens["sigDangerSoft"]), bg_subtle)
                live_floor = 5.0 if theme == "light" else 4.5
                assert _contrast_ratio(_parse_rgb(tokens["inkLive"]), live_bg) >= live_floor, (
                    f"[{label}] --ink-live contrast failed on composited --bg-subtle"
                )
                assert _contrast_ratio(_parse_rgb(tokens["inkActive"]), active_bg) >= live_floor, (
                    f"[{label}] --ink-active contrast failed on composited --bg-subtle"
                )
                assert _contrast_ratio(_parse_rgb(tokens["inkDanger"]), danger_bg) >= 4.5, (
                    f"[{label}] --ink-danger contrast failed on composited --bg-subtle"
                )

                # 4) ARIA landmarks & accessible icon buttons
                aria_audit = page.evaluate(
                    """() => {
                        const hasMain = Boolean(document.querySelector('main'));
                        const hasHeader = Boolean(document.querySelector('header'));
                        const unlabeled = [];
                        for (const btn of document.querySelectorAll('button')) {
                            const cs = getComputedStyle(btn);
                            if (cs.display === 'none' || cs.visibility === 'hidden') continue;
                            const rect = btn.getBoundingClientRect();
                            if (rect.width === 0 || rect.height === 0) continue;
                            const text = (btn.innerText || btn.textContent || '').trim();
                            const label = btn.getAttribute('aria-label') || btn.getAttribute('title') || '';
                            if (!text && !label) unlabeled.push(btn.getAttribute('data-testid') || btn.outerHTML.slice(0, 60));
                        }
                        return { hasMain, hasHeader, unlabeled };
                    }"""
                )
                assert aria_audit["hasMain"] and aria_audit["hasHeader"]
                assert aria_audit["unlabeled"] == [], f"[{label}] Unlabeled icon buttons: {aria_audit['unlabeled']}"

                # 5) Mobile idle shell <= 112px + touch targets >= 44px + can_logout header fit + desktop-only buttons hidden
                if is_mobile:
                    header_h = page.get_by_test_id("app-header").bounding_box()["height"]
                    dock_h = page.get_by_test_id("bottom-dock").bounding_box()["height"]
                    assert header_h + dock_h <= 112.0, (
                        f"[{label}] Mobile idle shell {header_h + dock_h}px exceeds 112px"
                    )
                    for testid in ("dock-cockpit", "dock-learn", "dock-more", "dock-stop-all", "header-theme-toggle"):
                        box = page.get_by_test_id(testid).bounding_box()
                        assert box is not None and box["height"] >= 44.0 and box["width"] >= 44.0, (
                            f"[{label}] Mobile touch target {testid} bounds {box} < 44x44px"
                        )
                    # Verify 0 IDLE pulse animations in Cockpit/main view when no GPU is running
                    idle_pulses = page.evaluate(
                        "() => document.querySelectorAll('main .lab-dot-pulse, main .lab-brand-pulse').length"
                    )
                    assert idle_pulses == 0, f"[{label}] Found {idle_pulses} IDLE pulse elements in <main>!"
                    logout_box = page.get_by_test_id("header-logout-btn").bounding_box()
                    assert logout_box is not None
                    assert 0.0 <= logout_box["x"] and (logout_box["x"] + logout_box["width"]) <= width + 0.5, (
                        f"[{label}] header-logout-btn clipped outside {width}px viewport: {logout_box}"
                    )
                    desktop_only_displays = page.evaluate(
                        """() => {
                            const res = {};
                            for (const tid of ['header-cmd-btn', 'header-lang-toggle']) {
                                const el = document.querySelector(`[data-testid="${tid}"]`);
                                if (el) res[tid] = getComputedStyle(el).display;
                            }
                            return res;
                        }"""
                    )
                    for tid, disp in desktop_only_displays.items():
                        assert disp == "none", f"[{label}] Desktop-only {tid} should have display:none, got {disp!r}"

                context.close()

            # 6) Desktop full-route i18n leak audit (/tools, /queue, /analytics, /admin, /learn) + real ToastStack geometry
            ctx_desk = browser.new_context(viewport={"width": 1440, "height": 900})
            ctx_desk.add_cookies([{"name": "mock_session", "value": admin_tok, "url": srv.base_url}])
            ctx_desk.add_init_script(
                "localStorage.setItem('colab_theme', 'dark'); localStorage.setItem('colab_lang', 'zh');"
            )
            pg_d = ctx_desk.new_page()
            pg_d.goto(srv.base_url, wait_until="domcontentloaded")
            pg_d.get_by_test_id("gpu-selector-panel").wait_for(state="visible", timeout=8000)

            for nav_tid, route_name in (
                ("nav-tools", "/tools"),
                ("nav-queue", "/queue"),
                ("nav-analytics", "/analytics"),
                ("nav-learn", "/learn"),
            ):
                pg_d.get_by_test_id(nav_tid).click()
                pg_d.wait_for_timeout(200)
                if route_name == "/learn":
                    tabs = pg_d.locator('[role="tablist"] [role="tab"]')
                    for idx in range(tabs.count()):
                        tabs.nth(idx).click()
                        pg_d.wait_for_timeout(160)
                        _assert_no_leaked_i18n_keys(pg_d, f"/learn#tab-{idx}")
                else:
                    _assert_no_leaked_i18n_keys(pg_d, route_name)

            pg_d.goto(f"{srv.base_url}/admin", wait_until="domcontentloaded")
            pg_d.get_by_test_id("admin-fleet-ready").wait_for(state="visible", timeout=10000)
            _assert_no_leaked_i18n_keys(pg_d, "/admin")

            # Return to `/` and trigger a real GPU start via browser UI so a real ToastStack notification appears
            pg_d.get_by_test_id("nav-cockpit").click()
            pg_d.get_by_test_id("gpu-selector-panel").wait_for(state="visible", timeout=8000)
            pg_d.get_by_test_id("preview-start-gpu-btn").click()
            pg_d.get_by_test_id("start-modal-confirm").wait_for(state="visible", timeout=5000)
            pg_d.get_by_test_id("start-modal-confirm").click()
            pg_d.get_by_test_id("toast-stack").locator("> *").first.wait_for(state="visible", timeout=8000)

            toast_geom = pg_d.evaluate(
                """() => {
                    const toast = document.querySelector('[data-testid="toast-stack"]');
                    if (!toast) return { exists: false, width: 0, height: 0, overlap: -1 };
                    const tr = toast.getBoundingClientRect();
                    let maxArea = 0;
                    for (const card of document.querySelectorAll('[data-testid^="gpu-card-"]')) {
                        const cr = card.getBoundingClientRect();
                        const dx = Math.max(0, Math.min(tr.right, cr.right) - Math.max(tr.left, cr.left));
                        const dy = Math.max(0, Math.min(tr.bottom, cr.bottom) - Math.max(tr.top, cr.top));
                        maxArea = Math.max(maxArea, dx * dy);
                    }
                    return { exists: true, width: tr.width, height: tr.height, overlap: maxArea };
                }"""
            )
            assert toast_geom["exists"] and toast_geom["width"] > 0 and toast_geom["height"] > 0
            assert toast_geom["overlap"] == 0, f"Live ToastStack overlaps gpu-card: {toast_geom}"
            ctx_desk.close()

            # 7) Mobile 390px running shell <= 156px, stop button >=44px inside LiveBillingBar, & real 2-tap stop!
            ctx_run = browser.new_context(viewport={"width": 390, "height": 844})
            ctx_run.add_cookies([{"name": "mock_session", "value": admin_tok, "url": srv.base_url}])
            ctx_run.add_init_script(
                "localStorage.setItem('colab_theme', 'dark'); localStorage.setItem('colab_lang', 'zh');"
            )
            page_run = ctx_run.new_page()
            page_run.goto(srv.base_url, wait_until="domcontentloaded")
            page_run.get_by_test_id("live-billing-bar").wait_for(state="visible", timeout=8000)

            hdr_box = page_run.get_by_test_id("app-header").bounding_box()
            dock_box = page_run.get_by_test_id("bottom-dock").bounding_box()
            bar_box = page_run.get_by_test_id("live-billing-bar").bounding_box()
            stop_box = page_run.get_by_test_id("mobile-live-stop-btn").bounding_box()
            logout_box = page_run.get_by_test_id("header-logout-btn").bounding_box()

            assert hdr_box and dock_box and bar_box and stop_box and logout_box
            assert hdr_box["height"] + dock_box["height"] + bar_box["height"] <= 156.0, (
                f"Mobile running shell {hdr_box['height'] + dock_box['height'] + bar_box['height']}px exceeds 156px"
            )
            assert logout_box["x"] >= 0.0 and (logout_box["x"] + logout_box["width"]) <= 390.5
            assert stop_box["height"] >= 44.0, f"mobile-live-stop-btn height {stop_box['height']} < 44px"
            assert (
                stop_box["y"] >= bar_box["y"] - 1.0
                and (stop_box["y"] + stop_box["height"]) <= (bar_box["y"] + bar_box["height"]) + 1.0
                and stop_box["x"] >= bar_box["x"] - 1.0
                and (stop_box["x"] + stop_box["width"]) <= (bar_box["x"] + bar_box["width"]) + 1.0
            ), f"mobile-live-stop-btn {stop_box} protrudes outside live-billing-bar {bar_box}"

            # Real 2-tap browser stop flow -> live-billing-bar MUST disappear
            page_run.get_by_test_id("mobile-live-stop-btn").click()
            confirm_btn = page_run.get_by_test_id("stop-session-confirm")
            confirm_btn.wait_for(state="visible", timeout=4000)
            confirm_btn.click()
            page_run.get_by_test_id("live-billing-bar").wait_for(state="hidden", timeout=8000)

            ctx_run.close()
            browser.close()


@pytest.mark.e2e
def test_r3_mobile_dock_roles_real_tap_live_billing_two_row_and_terminal_clamp(
    tmp_path: Path,
    mock_auth_plugin_factory,
) -> None:
    """BP-FE-MAJ-01 & BP-FE-MAJ-02: Admin 4-slot vs User 3-slot BottomDock real .tap(), 48px 2-row bar, TerminalDrawer clamp + 34px inset."""
    plugin, plugin_spec = mock_auth_plugin_factory()
    admin_tok, _ = plugin.issue_token("usr_admin_0001")
    member_tok, _ = plugin.issue_token("usr_member_0003")

    with run_mock_server(
        tmp_path,
        env_overrides={
            "COLAB_AUTH_MODE": "plugin",
            "COLAB_AUTH_PLUGIN": plugin_spec,
        },
    ) as srv:
        with sync_playwright() as p:
            browser = launch_browser(p)

            # 1) Non-admin 3-slot BottomDock at 320x568 & 390x844 (ZH & EN): dock-stop-all MUST NOT render!
            for vw, vh, lang in ((320, 568, "zh"), (390, 844, "en")):
                ctx_u = browser.new_context(viewport={"width": vw, "height": vh}, has_touch=True, is_mobile=True)
                ctx_u.add_cookies([{"name": "mock_session", "value": member_tok, "url": srv.base_url}])
                ctx_u.add_init_script(f"localStorage.setItem('colab_theme', 'light'); localStorage.setItem('colab_lang', '{lang}');")
                pg_u = ctx_u.new_page()
                pg_u.goto(srv.base_url, wait_until="domcontentloaded")
                pg_u.get_by_test_id("bottom-dock").wait_for(state="visible", timeout=8000)
                assert pg_u.locator('[data-testid="dock-stop-all"]').count() == 0, (
                    f"[user {vw}x{vh} {lang}] Non-admin MUST NOT see dock-stop-all!"
                )
                assert pg_u.evaluate("() => document.documentElement.scrollWidth - window.innerWidth") <= 0
                for tid in ("dock-cockpit", "dock-learn", "dock-more"):
                    b = pg_u.get_by_test_id(tid).bounding_box()
                    assert b and b["width"] >= 44.0 and b["height"] >= 44.0
                # Real touch .tap() navigates to /learn
                pg_u.get_by_test_id("dock-learn").tap()
                pg_u.get_by_test_id("learn-view").wait_for(state="visible", timeout=8000)
                ctx_u.close()

            # 2) Admin 4-slot BottomDock real .tap() at 320x568 & 390x844 + 48px 2-row LiveBillingBar + TerminalDrawer clamp + 34px inset
            ctx_a = browser.new_context(viewport={"width": 320, "height": 568}, has_touch=True, is_mobile=True)
            ctx_a.add_cookies([{"name": "mock_session", "value": admin_tok, "url": srv.base_url}])
            ctx_a.add_init_script("localStorage.setItem('colab_theme', 'light'); localStorage.setItem('colab_lang', 'en');")
            pg_a = ctx_a.new_page()
            pg_a.goto(srv.base_url, wait_until="domcontentloaded")
            pg_a.get_by_test_id("bottom-dock").wait_for(state="visible", timeout=8000)
            assert pg_a.evaluate("() => document.documentElement.scrollWidth - window.innerWidth") <= 0
            for tid in ("dock-cockpit", "dock-learn", "dock-more", "dock-stop-all"):
                b = pg_a.get_by_test_id(tid).bounding_box()
                assert b and b["width"] >= 44.0 and b["height"] >= 44.0, f"Admin 320px {tid} bounds {b}"

            # Real .tap() on dock-stop-all opens emergency stop bottom sheet -> Cancel receives focus & closes cleanly
            pg_a.get_by_test_id("dock-stop-all").tap()
            cancel_btn = pg_a.locator('[data-cancel-focus="true"]').first
            cancel_btn.wait_for(state="visible", timeout=5000)
            cancel_btn.tap()
            cancel_btn.wait_for(state="hidden", timeout=5000)

            # Switch to 390x844, start a GPU, verify 48px 2-row LiveBillingBar zero truncation & TerminalDrawer clamp + simulated 34px bottom inset
            pg_a.set_viewport_size({"width": 390, "height": 844})
            pg_a.get_by_test_id("preview-start-gpu-btn").tap()
            pg_a.get_by_test_id("start-modal-confirm").wait_for(state="visible", timeout=5000)
            pg_a.get_by_test_id("start-modal-confirm").tap()
            pg_a.get_by_test_id("live-billing-bar").wait_for(state="visible", timeout=8000)

            bar_info = pg_a.evaluate(
                """() => {
                    const bar = document.querySelector('[data-testid="live-billing-bar"]');
                    const r1 = document.querySelector('[data-testid="live-billing-row1"]');
                    const r2 = document.querySelector('[data-testid="live-billing-row2"]');
                    const stop = document.querySelector('[data-testid="mobile-live-stop-btn"]');
                    return {
                        barH: bar ? bar.getBoundingClientRect().height : 0,
                        r1Clip: r1 ? (r1.scrollWidth > r1.clientWidth + 1) : true,
                        r2Clip: r2 ? (r2.scrollWidth > r2.clientWidth + 1) : true,
                        stopW: stop ? stop.getBoundingClientRect().width : 0,
                        stopH: stop ? stop.getBoundingClientRect().height : 0,
                        shellBottom: getComputedStyle(document.documentElement).getPropertyValue('--shell-bottom').trim(),
                    };
                }"""
            )
            assert 46.0 <= bar_info["barH"] <= 52.0, f"LiveBillingBar expected ~48px, got {bar_info}"
            assert not bar_info["r1Clip"] and not bar_info["r2Clip"], f"LiveBillingBar text clipped: {bar_info}"
            assert bar_info["stopW"] >= 44.0 and bar_info["stopH"] >= 44.0
            assert "56px" in bar_info["shellBottom"] and "48px" in bar_info["shellBottom"], (
                f"Expected dock(56px)+bar(48px) --shell-bottom when active, got {bar_info['shellBottom']!r}"
            )

            # Open TerminalDrawer via MoreSheet -> verify clamp above LiveBillingBar + simulated 34px bottom inset + orientation change
            pg_a.get_by_test_id("dock-more").tap()
            log_btn = pg_a.locator('button:has-text("Logs"), button:has-text("日志")').first
            if log_btn.is_visible():
                log_btn.tap()
                pg_a.get_by_test_id("terminal-drawer").wait_for(state="visible", timeout=5000)
                # Simulate 34px safe-area bottom inset via CSS custom property override & verify zero overlap
                pg_a.evaluate("() => document.documentElement.style.setProperty('--shell-bottom', 'calc(104px + 34px)')")
                pg_a.wait_for_timeout(120)
                overlap = pg_a.evaluate(
                    """() => {
                        const td = document.querySelector('[data-testid="terminal-drawer"]')?.getBoundingClientRect();
                        const bar = document.querySelector('[data-testid="live-billing-bar"]')?.getBoundingClientRect();
                        const hdr = document.querySelector('[data-testid="app-header"]')?.getBoundingClientRect();
                        if (!td || !bar || !hdr) return { ok: false };
                        return {
                            ok: td.bottom <= bar.top + 1 && td.top >= hdr.bottom - 1,
                            tdTop: td.top, tdBottom: td.bottom, barTop: bar.top, hdrBottom: hdr.bottom
                        };
                    }"""
                )
                assert overlap.get("ok"), f"TerminalDrawer overlapped header or LiveBillingBar: {overlap}"

            # Orientation change 844x390 landscape -> 0px horizontal overflow
            pg_a.set_viewport_size({"width": 844, "height": 390})
            pg_a.wait_for_timeout(150)
            assert pg_a.evaluate("() => document.documentElement.scrollWidth - window.innerWidth") <= 0

            ctx_a.close()
            browser.close()

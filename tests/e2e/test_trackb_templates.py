"""G3/G4 Optional Read-Only Companion Template, Mailer & Store Gate (gracefully skips in standalone OSS CI).

Discovers optional companion SSO mirror directory strictly via env var `COLAB_TRACKB_DIR`
(zero hardcoded paths or temp fallbacks per Round-3 hygiene contract).
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import sys
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

from . import launch_browser

REPO_ROOT = Path(__file__).resolve().parents[2]
DESIGN_TOKENS_CSS = REPO_ROOT / "frontend" / "public" / "assets" / "design-tokens.css"
LAB_PRIMITIVES_CSS = REPO_ROOT / "frontend" / "public" / "assets" / "lab-primitives.css"


def _resolve_companion_dir() -> Path | None:
    env_dir = (os.environ.get("COLAB_TRACKB_DIR") or "").strip()
    if not env_dir:
        return None
    candidate = Path(env_dir)
    return candidate if candidate.is_dir() else None


@pytest.mark.e2e
def test_companion_login_and_admin_html_dark_light_tokens() -> None:
    """Verify companion login.html & admin.html consume shared tokens and render exact dark/light canvas."""
    comp_dir = _resolve_companion_dir()
    if comp_dir is None:
        pytest.skip("Optional companion SSO mirror directory not present in standalone OSS environment")

    tokens_css = DESIGN_TOKENS_CSS.read_text(encoding="utf-8")
    primitives_css = LAB_PRIMITIVES_CSS.read_text(encoding="utf-8")
    inlined_style = f"<style>{tokens_css}\n{primitives_css}</style>"

    templates = [comp_dir / "templates" / "login.html", comp_dir / "templates" / "admin.html"]
    existing = [t for t in templates if t.is_file()]
    if not existing:
        existing = [p for p in (comp_dir / "login.html", comp_dir / "admin.html") if p.is_file()]
    assert existing, f"No login.html/admin.html templates found under {comp_dir}"

    with sync_playwright() as p:
        browser = launch_browser(p)
        for tmpl_path in existing:
            raw_html = tmpl_path.read_text(encoding="utf-8")
            base_rendered = raw_html.replace("/*__DESIGN_TOKENS__*/", tokens_css).replace(
                "/*__LAB_PRIMITIVES__*/", primitives_css
            )
            if inlined_style not in base_rendered and "</head>" in base_rendered:
                base_rendered = base_rendered.replace("</head>", f"{inlined_style}</head>", 1)

            for theme, expected_bg in (("dark", "rgb(9, 10, 11)"), ("light", "rgb(245, 245, 243)")):
                rendered = base_rendered.replace(
                    "<!-- LAB_THEME_ATTR -->", f'class="{theme}" data-theme="{theme}"'
                )
                context = browser.new_context(viewport={"width": 1280, "height": 800})
                page = context.new_page()
                page.set_content(rendered, wait_until="domcontentloaded")
                page.evaluate(
                    f"""() => {{
                        document.documentElement.classList.remove('dark', 'light');
                        document.documentElement.classList.add('{theme}');
                        document.documentElement.setAttribute('data-theme', '{theme}');
                    }}"""
                )
                page.wait_for_timeout(160)
                bg = page.evaluate("() => getComputedStyle(document.body).backgroundColor")
                assert bg == expected_bg, f"{tmpl_path.name} ({theme}): expected {expected_bg}, got {bg}"
                context.close()
        browser.close()


@pytest.mark.e2e
def test_companion_mailer_560px_table_html_under_30kb_no_svg_no_subject_otp() -> None:
    """Verify companion mailer renders 560px <table> HTML <= 30 KB with zero <svg> and zero subject OTP."""
    comp_dir = _resolve_companion_dir()
    if comp_dir is None:
        pytest.skip("Optional companion SSO mirror directory not present in standalone OSS environment")

    mailer_candidates = sorted(comp_dir.rglob("*mailer*.py"))
    if not mailer_candidates:
        pytest.skip("No mailer module found in companion directory")

    mailer_path = mailer_candidates[0]
    spec = importlib.util.spec_from_file_location("companion_mailer_readonly", str(mailer_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    otp_fn = getattr(mod, "render_otp_email", None)
    if callable(otp_fn):
        subject, text_body, html_body = otp_fn(
            display_name="Lab Member",
            code="654321",
            ttl_minutes=10,
        )
        assert "654321" not in subject, f"OTP code leaked into email Subject: {subject!r}"
        assert "654321" in text_body and "654321" in html_body
        assert len(html_body.encode("utf-8")) <= 30_720
        assert "<table" in html_body.lower()
        assert "560" in html_body
        assert "<svg" not in html_body.lower()
        assert "<img" not in html_body.lower()
    else:
        src = mailer_path.read_text(encoding="utf-8")
        assert "<table" in src.lower()
        assert "560" in src
        assert not re.search(r"Subject.*\{.*(?:otp|code).*\}", src, flags=re.IGNORECASE)


@pytest.mark.e2e
def test_companion_member_store_enqueue_mail_job_and_resend(tmp_path: Path) -> None:
    """Verify companion AsyncMemberStore.enqueue_mail_job(), PERMANENT_FAILURE transition, and manual resend."""
    comp_dir = _resolve_companion_dir()
    if comp_dir is None:
        pytest.skip("Optional companion SSO mirror directory not present in standalone OSS environment")

    store_candidates = sorted(comp_dir.rglob("*member_store*.py"))
    if not store_candidates:
        pytest.skip("No member store module found in companion directory")

    store_path = store_candidates[0]
    deps_dir = comp_dir / ".deps"
    added_paths: list[str] = []
    for p_dir in (comp_dir, deps_dir):
        if p_dir.is_dir() and str(p_dir) not in sys.path:
            sys.path.insert(0, str(p_dir))
            added_paths.append(str(p_dir))

    spec = importlib.util.spec_from_file_location("companion_member_store_readonly", str(store_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
        store_cls = getattr(mod, "AsyncMemberStore", None)
        if store_cls is None:
            pytest.skip("AsyncMemberStore not exported by companion member store")

        db_path = tmp_path / "companion_members_e2e.db"

        async def _exercise() -> None:
            store = store_cls(db_path)
            if hasattr(store, "start"):
                await store.start()
            try:
                job, created = await store.enqueue_mail_job(
                    dedupe_key="e2e-approved-1",
                    kind="approved",
                    recipient_email="student@example.invalid",
                    subject="Workspace Access Approved",
                    payload={"display_name": "Lab Student", "quota_mode": "0cu_academy"},
                )
                assert created is True
                assert job["status"] == "QUEUED"
                assert job["subject"] == "Workspace Access Approved"

                claimed = await store.claim_next_mail_job()
                assert claimed is not None and claimed["id"] == job["id"]
                assert claimed["status"] == "SENDING"

                failed = await store.update_mail_job_outcome(
                    job["id"],
                    status="PERMANENT_FAILURE",
                    last_error_code="SMTP_550_RECIPIENT_REJECTED",
                )
                assert failed is not None
                assert failed["status"] == "PERMANENT_FAILURE"
                assert failed["last_error_code"] == "SMTP_550_RECIPIENT_REJECTED"

                resent = await store.create_manual_resend_job(job["id"], actor="usr_admin_0001")
                assert resent is not None
                assert resent["status"] == "QUEUED"
                assert resent["id"] == job["id"]  # TB-02: in-place resend updates existing row
            finally:
                if hasattr(store, "close"):
                    await store.close()
                elif hasattr(store, "stop"):
                    await store.stop()

        asyncio.run(_exercise())
    finally:
        sys.modules.pop(spec.name, None)
        for p_str in added_paths:
            if p_str in sys.path:
                sys.path.remove(p_str)

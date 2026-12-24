"""Real-Chrome Human-Perspective E2E & Visual QA harness for colab_easy2use.

Launches an isolated backend instance on 127.0.0.1:18999 with:
  - COLAB_MOCK_MODE=1 (ZERO real Colab CU ever burned)
  - COLAB_AUTH_MODE=none
  - Temporary SQLite DB & isolated Chrome user-data-dir

Can be run standalone:
    .venv/Scripts/python.exe tests/e2e_human_chrome.py
Or via pytest:
    .venv/Scripts/python.exe -m pytest -m e2e tests/e2e_human_chrome.py -s
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from playwright.sync_api import BrowserContext, Page, Response, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCREENSHOT_DIR = REPO_ROOT / "_local_swarm" / "qa_screenshots"
HOST = "127.0.0.1"
PORT = 18999
BASE_URL = f"http://{HOST}:{PORT}"


@dataclass
class InstrumentationLog:
    page_errors: list[str] = field(default_factory=list)
    console_errors: list[str] = field(default_factory=list)
    http_errors: list[str] = field(default_factory=list)
    dialogs: list[str] = field(default_factory=list)
    failed_requests: list[str] = field(default_factory=list)

    def attach(self, page: Page) -> None:
        page.on("pageerror", lambda err: self.page_errors.append(f"pageerror: {err}"))
        page.on(
            "console",
            lambda msg: self.console_errors.append(f"console.{msg.type}: {msg.text}")
            if msg.type == "error"
            else None,
        )
        page.on(
            "dialog",
            lambda dlg: (
                self.dialogs.append(f"native dialog ({dlg.type}): {dlg.message}"),
                dlg.dismiss(),
            ),
        )
        page.on(
            "requestfailed",
            lambda req: self.failed_requests.append(
                f"requestfailed: {req.method} {req.url} -> {req.failure}"
            ),
        )
        page.on("response", self._on_response)

    def _on_response(self, resp: Response) -> None:
        if resp.status >= 400:
            self.http_errors.append(f"HTTP {resp.status}: {resp.request.method} {resp.url}")

    def assert_clean(self, context_label: str) -> None:
        problems: list[str] = []
        if self.page_errors:
            problems.append(f"pageerrors={self.page_errors}")
        if self.console_errors:
            problems.append(f"console_errors={self.console_errors}")
        if self.http_errors:
            problems.append(f"http_errors={self.http_errors}")
        if self.dialogs:
            problems.append(f"native_dialogs={self.dialogs}")
        if self.failed_requests:
            non_abort = [r for r in self.failed_requests if "ERR_ABORTED" not in r]
            if non_abort:
                problems.append(f"failed_requests={non_abort}")
        assert not problems, f"[{context_label}] Instrumentation failures: " + " | ".join(problems)


def _wait_for_port_free(host: str, port: int, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, port)) != 0:
                return
        time.sleep(0.1)


def _wait_for_health(url: str, proc: subprocess.Popen[str], timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(
                f"Backend exited prematurely with code {proc.returncode}.\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        try:
            with urllib.request.urlopen(f"{url}/api/v1/health/live", timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Backend did not become healthy at {url} within {timeout}s")


def start_isolated_server(tmp_dir: Path) -> subprocess.Popen[str]:
    _wait_for_port_free(HOST, PORT)
    db_path = tmp_dir / "qa_e2e.sqlite3"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(BACKEND_DIR),
            "COLAB_MOCK_MODE": "1",
            "COLAB_AUTH_MODE": "none",
            "COLAB_DB_PATH": str(db_path),
            "COLAB_HOST": HOST,
            "COLAB_PORT": str(PORT),
            "PYTHONUNBUFFERED": "1",
        }
    )
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "colab_easy2use.main:create_app",
        "--factory",
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _wait_for_health(BASE_URL, proc)
    return proc


def snap(page: Page, name: str, full_page: bool = False) -> Path:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    out = SCREENSHOT_DIR / f"{name}.png"
    page.screenshot(path=str(out), full_page=full_page)
    return out


def check_no_horizontal_overflow(page: Page, label: str) -> None:
    metrics = page.evaluate(
        """() => ({
            scrollWidth: document.documentElement.scrollWidth,
            clientWidth: document.documentElement.clientWidth,
            bodyScrollWidth: document.body ? document.body.scrollWidth : 0
        })"""
    )
    assert metrics["scrollWidth"] <= metrics["clientWidth"], (
        f"[{label}] Horizontal overflow detected: scrollWidth={metrics['scrollWidth']} > "
        f"clientWidth={metrics['clientWidth']} (body={metrics['bodyScrollWidth']})"
    )


def check_mobile_touch_targets(page: Page, label: str, failures: list[str]) -> None:
    small_targets = page.evaluate(
        """() => {
            const out = [];
            const els = document.querySelectorAll('nav a, nav button, [role="tab"], button, a[href], select, input[type="checkbox"]');
            for (const el of els) {
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden') continue;
                const rawRect = el.getBoundingClientRect();
                if (rawRect.width === 0 || rawRect.height === 0) continue;
                const labelEl = (el.tagName === 'INPUT' && el.type === 'checkbox') ? el.closest('label') : null;
                const rect = labelEl ? labelEl.getBoundingClientRect() : rawRect;
                if (rect.height < 44 || rect.width < 44) {
                    out.push({
                        tag: el.tagName,
                        testId: el.getAttribute('data-testid') || '',
                        text: (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 40),
                        w: Math.round(rect.width),
                        h: Math.round(rect.height),
                    });
                }
            }
            return out;
        }"""
    )
    if small_targets:
        failures.append(f"[{label}] Mobile touch targets <44x44px: {small_targets[:8]}")


def assert_no_missing_i18n_keys(page: Page, label: str) -> None:
    body_text = page.locator("body").inner_text()
    suspicious = re.findall(r"\b[a-z]+\.[a-z0-9_]+\.[a-z0-9_.]+\b", body_text)
    bad = [
        s
        for s in suspicious
        if not s.startswith(("v1.", "e.g.", "i.e."))
        and not any(ext in s for ext in (".py", ".ts", ".json", ".jsonl", ".csv", ".sh"))
    ]
    assert not bad, f"[{label}] Possible untranslated i18n keys rendered: {bad[:10]}"
    assert "undefined" not in body_text.lower(), f"[{label}] Literal 'undefined' rendered in UI"
    assert not re.findall(r"\bNaN\b", body_text), f"[{label}] Literal 'NaN' rendered in UI"


def run_desktop_flows(page: Page, inst: InstrumentationLog, failures: list[str]) -> None:
    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Fresh visit -> instant cached CU rendered (2499.11 visible quickly, NO stuck loading)
    t0 = time.perf_counter()
    page.goto(BASE_URL, wait_until="domcontentloaded")
    page.locator("text=2499.11").first.wait_for(state="visible", timeout=4000)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    check(elapsed_ms < 5000, f"Cached CU balance took too long: {elapsed_ms:.0f}ms")
    body_text = page.locator("body").inner_text()
    check("加载中..." not in body_text, "Cockpit stuck on '加载中...' on fresh visit")
    check_no_horizontal_overflow(page, "desktop-1440-cockpit-dark-zh")
    assert_no_missing_i18n_keys(page, "desktop-1440-cockpit-dark-zh")
    snap(page, "01_desktop_1440_cockpit_dark_zh")

    # 2. GPU Cockpit: toggle Economy / Balanced / Fastest Juicer mode
    juicer_card = page.get_by_test_id("cu-juicer-card")
    page.get_by_test_id("juicer-economy").click()
    page.wait_for_timeout(150)
    econ_text = juicer_card.inner_text()
    page.get_by_test_id("juicer-fastest").click()
    page.wait_for_timeout(150)
    fast_text = juicer_card.inner_text()
    check(econ_text != fast_text, "Juicer mode toggle (Economy vs Fastest) did not update outcome cards")
    page.get_by_test_id("juicer-balanced").click()
    page.wait_for_timeout(150)

    # Select G4 then L4
    page.get_by_test_id("gpu-card-G4").click()
    check("G4" in page.get_by_test_id("start-gpu-btn").inner_text(), "Selecting G4 did not update start button")
    page.get_by_test_id("gpu-card-L4").click()
    check("L4" in page.get_by_test_id("start-gpu-btn").inner_text(), "Selecting L4 did not update start button")

    # Open Start Cost-Preview Modal -> Cancel (verify 0 active runtimes)
    page.get_by_test_id("start-gpu-btn").click()
    page.get_by_test_id("start-gpu-modal").wait_for(state="visible", timeout=3000)
    allow_sched = page.get_by_test_id("modal-allow-scheduler-checkbox")
    allow_sched.wait_for(state="visible", timeout=2000)
    check(not allow_sched.is_checked(), "modal-allow-scheduler-checkbox should default to false for interactive start")
    snap(page, "02_desktop_start_cost_preview_modal")
    page.get_by_test_id("cancel-start-gpu-btn").click()
    page.get_by_test_id("start-gpu-modal").wait_for(state="hidden", timeout=3000)
    state_after_cancel = page.evaluate("() => fetch('/api/v1/state').then(r => r.json())")
    check(
        state_after_cancel["usage"]["active_assignments"] == 0,
        f"Expected 0 active assignments after modal cancel, got {state_after_cancel['usage']}",
    )

    # P1-04(c): Modal keyboard focus restoration on Escape (Start GPU Cost-Preview Modal)
    start_btn = page.get_by_test_id("start-gpu-btn")
    start_btn.focus()
    page.wait_for_timeout(50)
    page.keyboard.press("Enter")
    page.get_by_test_id("start-gpu-modal").wait_for(state="visible", timeout=3000)
    page.wait_for_timeout(80)
    page.keyboard.press("Escape")
    page.get_by_test_id("start-gpu-modal").wait_for(state="hidden", timeout=3000)
    page.wait_for_timeout(100)
    restored_testid = page.evaluate(
        "() => document.activeElement ? document.activeElement.getAttribute('data-testid') : null"
    )
    check(
        restored_testid == "start-gpu-btn",
        f"Modal Escape did not restore focus to start-gpu-btn (got {restored_testid!r})",
    )

    # Reopen -> Verify Rapid Double-Click triggers EXACTLY ONE allocation -> telemetry updates -> reload persists
    before_start_state = page.evaluate("() => fetch('/api/v1/state').then(r => r.json())")
    sessions_before = len(before_start_state.get("sessions", []))
    gpu_start_posts: list[str] = []

    def _track_start_req(req) -> None:
        if req.method == "POST" and "/api/v1/gpu/start" in req.url:
            gpu_start_posts.append(req.url)

    page.on("request", _track_start_req)
    page.get_by_test_id("start-gpu-btn").click()
    page.get_by_test_id("start-gpu-modal").wait_for(state="visible", timeout=3000)
    # P1-04(a): Rapid double-click on Start GPU confirm triggers exactly one allocation
    page.get_by_test_id("confirm-start-gpu-btn").dblclick(force=True)
    page.get_by_test_id("start-gpu-modal").wait_for(state="hidden", timeout=5000)
    page.remove_listener("request", _track_start_req)

    page.get_by_test_id("active-runtime-banner").wait_for(state="visible", timeout=6000)
    page.wait_for_function(
        """async () => {
            const r = await fetch('/api/v1/state');
            const d = await r.json();
            return d.usage && d.usage.active_assignments >= 1
                && d.active_session && d.active_session.status === 'RUNNING'
                && Array.isArray(d.telemetry_history) && d.telemetry_history.length > 0;
        }""",
        timeout=10000,
    )
    after_start_state = page.evaluate("() => fetch('/api/v1/state').then(r => r.json())")
    sessions_after = len(after_start_state.get("sessions", []))
    check(
        after_start_state["usage"]["active_assignments"] == 1
        and sessions_after == sessions_before + 1,
        f"Rapid double-click created unexpected allocation count: active={after_start_state['usage']['active_assignments']}, sessions {sessions_before}->{sessions_after}, posts={len(gpu_start_posts)}",
    )
    page.wait_for_timeout(1200)
    snap(page, "03_desktop_1440_cockpit_running")

    # Reload & verify runtime persists
    page.reload(wait_until="domcontentloaded")
    page.locator("text=2499.11").first.wait_for(state="visible", timeout=4000)
    page.get_by_test_id("active-runtime-banner").wait_for(state="visible", timeout=4000)
    persisted_state = page.evaluate("() => fetch('/api/v1/state').then(r => r.json())")
    check(persisted_state["usage"]["active_assignments"] >= 1, "Active runtime lost after reload")

    # 3. Live Terminal Drawer expand, search, filter, collapse
    page.get_by_test_id("terminal-drawer-toggle").click()
    page.get_by_test_id("terminal-drawer-body").wait_for(state="visible", timeout=3000)
    page.get_by_test_id("terminal-search").fill("L4")
    page.wait_for_timeout(150)
    page.get_by_test_id("terminal-filter-info").click()
    page.wait_for_timeout(150)
    page.get_by_test_id("terminal-filter-all").click()
    page.get_by_test_id("terminal-search").fill("")
    page.wait_for_timeout(150)
    snap(page, "04_desktop_terminal_drawer_open")
    page.get_by_test_id("terminal-drawer-toggle").click()
    page.get_by_test_id("terminal-drawer-body").wait_for(state="hidden", timeout=3000)

    # 4. Tool Launchpad (/tools)
    page.get_by_test_id("nav-tools").click()
    page.get_by_test_id("tools-view").wait_for(state="visible", timeout=4000)
    page.get_by_test_id("recipe-card-llama").wait_for(state="visible", timeout=4000)
    page.wait_for_timeout(200)
    check_no_horizontal_overflow(page, "desktop-1440-tools")
    # P2-4 check: FileBrowser must NOT claim Ready/运行就绪 before being deployed
    files_text = page.get_by_test_id("recipe-card-files").inner_text()
    check(
        "运行就绪" not in files_text and "Ready" not in files_text,
        f"FileBrowser falsely shows Ready before deployment: {files_text}",
    )
    snap(page, "05_desktop_1440_tools")

    # Filter categories & verify Pre-flight VRAM Fit badges
    page.get_by_test_id("cat-pill-finetune").click()
    page.wait_for_timeout(150)
    check(
        page.get_by_test_id("recipe-card-llama").count() > 0
        and page.get_by_test_id("recipe-card-llama").is_visible(),
        "ToolsView category filter 'finetune' shows 0 results for LLaMA-Factory (category mismatch with backend 'training')",
    )
    page.get_by_test_id("cat-pill-media").click()
    page.wait_for_timeout(150)
    check(
        page.get_by_test_id("recipe-card-comfy").count() > 0
        and page.get_by_test_id("recipe-card-comfy").is_visible(),
        "ToolsView category filter 'media' shows 0 results for ComfyUI (category mismatch with backend 'generation')",
    )
    page.get_by_test_id("cat-pill-ops").click()
    page.wait_for_timeout(150)
    check(
        page.get_by_test_id("recipe-card-files").count() > 0
        and page.get_by_test_id("recipe-card-files").is_visible(),
        "ToolsView category filter 'ops' shows 0 results for FileBrowser (category mismatch with backend 'utility'/'monitoring'/'learning')",
    )
    page.get_by_test_id("cat-pill-all").click()
    page.wait_for_timeout(150)

    # Deploy LLaMA-Factory -> confirm -> verify status transitions
    page.get_by_test_id("deploy-llama").click()
    page.get_by_test_id("deploy-tool-modal").wait_for(state="visible", timeout=3000)
    page.get_by_test_id("confirm-deploy-btn").click()
    page.get_by_test_id("deploy-tool-modal").wait_for(state="hidden", timeout=6000)
    page.wait_for_timeout(400)
    llama_text = page.get_by_test_id("recipe-card-llama").inner_text()
    check(
        any(s in llama_text for s in ("正在部署", "运行就绪", "Deploying", "Ready")),
        f"Expected LLaMA-Factory status transition after deploy, got: {llama_text}",
    )

    # 5. CU Juicer Batch Queue (/queue)
    page.get_by_test_id("nav-queue").click()
    page.get_by_test_id("queue-view").wait_for(state="visible", timeout=4000)
    check_no_horizontal_overflow(page, "desktop-1440-queue")

    # Create 2 jobs so priority move is visible & testable
    for jname in ("QA LoRA Test Job", "QA Second Batch Job"):
        page.get_by_test_id("new-job-btn").click()
        page.get_by_test_id("create-job-modal").wait_for(state="visible", timeout=3000)
        page.locator("#new-job-name").fill(jname)
        page.get_by_test_id("submit-create-job").click()
        page.get_by_test_id("create-job-modal").wait_for(state="hidden", timeout=4000)
        page.locator(f"text={jname}").first.wait_for(state="visible", timeout=4000)

    # Toggle auto-stop-on-drain off & check persistence
    auto_stop = page.get_by_test_id("auto-stop-drain-toggle")
    before_checked = auto_stop.get_attribute("aria-checked")
    auto_stop.click()
    page.wait_for_timeout(250)
    after_checked = auto_stop.get_attribute("aria-checked")
    check(before_checked != after_checked, "Auto-stop-on-drain toggle did not flip aria-checked")

    # Move priority of second job up
    page.locator("button[aria-label*='QA Second Batch Job']").first.click()
    page.wait_for_timeout(250)

    # Pause & Resume queue
    pause_btn = page.get_by_test_id("queue-pause-toggle")
    pause_btn.click()
    page.wait_for_timeout(250)
    pause_btn.click()
    page.wait_for_timeout(250)

    # Reload & verify persistence
    page.reload(wait_until="domcontentloaded")
    page.locator("text=QA LoRA Test Job").first.wait_for(state="visible", timeout=4000)
    check(
        page.get_by_test_id("auto-stop-drain-toggle").get_attribute("aria-checked") == after_checked,
        "auto-stop-on-drain state did not persist across reload",
    )
    snap(page, "06_desktop_1440_queue")

    # Restore auto-stop-on-drain to true and cancel created jobs
    if after_checked != "true":
        page.get_by_test_id("auto-stop-drain-toggle").click()
        page.wait_for_timeout(200)
    for _ in range(2):
        cancel_btn = page.get_by_test_id("jobs-list").locator("button:has-text('取消'), button:has-text('Cancel')").first
        if cancel_btn.count() > 0 and cancel_btn.is_visible():
            cancel_btn.click()
            page.wait_for_timeout(250)

    # 6. 0-CU AI Learning Studio (/learn)
    page.get_by_test_id("nav-learn").click()
    page.get_by_test_id("learn-view").wait_for(state="visible", timeout=4000)
    page.get_by_test_id("sim-zero-cu-badge").wait_for(state="visible", timeout=3000)
    check(
        "Simulation · 0 CU" in page.get_by_test_id("sim-zero-cu-badge").inner_text(),
        "Missing Simulation · 0 CU badge on /learn",
    )
    check_no_horizontal_overflow(page, "desktop-1440-learn-lora")

    # Adjust LoRA rank slider & verify trainable params update
    rank_slider = page.get_by_test_id("lora-rank-slider")
    before_params = page.get_by_test_id("lora-trainable-readout").inner_text()
    rank_slider.fill("64")
    rank_slider.dispatch_event("change")
    page.wait_for_timeout(300)
    after_params = page.get_by_test_id("lora-trainable-readout").inner_text()
    check(before_params != after_params, f"LoRA rank slider did not update trainable params ({before_params})")
    snap(page, "07_desktop_1440_learn_lora")

    # Switch to VRAM Calculator & toggle NF4/FP16 verifying recommendation updates
    page.get_by_test_id("tab-vram").click()
    page.get_by_test_id("panel-vram").wait_for(state="visible", timeout=3000)
    page.get_by_test_id("quant-fp16").click()
    page.wait_for_timeout(250)
    fp16_panel = page.get_by_test_id("panel-vram").inner_text()
    page.get_by_test_id("quant-nf4").click()
    page.wait_for_timeout(250)
    nf4_panel = page.get_by_test_id("panel-vram").inner_text()
    check(fp16_panel != nf4_panel, "Toggling FP16 vs NF4 did not update VRAM breakdown/recommendation")
    snap(page, "08_desktop_1440_learn_vram")

    # Diffusion Lab sliders
    page.get_by_test_id("tab-diffusion").click()
    page.get_by_test_id("panel-diffusion").wait_for(state="visible", timeout=3000)
    steps_slider = page.locator("#diff-steps-slider")
    steps_slider.fill("40")
    steps_slider.dispatch_event("change")
    page.wait_for_timeout(200)

    # Dataset JSONL Visual Studio
    page.get_by_test_id("tab-dataset").click()
    page.get_by_test_id("panel-dataset").wait_for(state="visible", timeout=3000)
    page.get_by_test_id("load-starter-btn").click()
    page.wait_for_timeout(400)
    editor = page.get_by_test_id("dataset-jsonl-editor")
    starter_val = editor.input_value()
    check(len(starter_val.strip()) > 10, "Starter dataset did not populate JSONL editor")

    # Inject broken JSON -> verify inline line error -> fix -> validate -> save!
    editor.fill(starter_val.strip() + "\n{broken_json_line")
    page.get_by_test_id("validate-dataset-btn").click()
    page.wait_for_timeout(350)
    snap(page, "09_desktop_1440_learn_dataset_error")
    err_box = page.get_by_test_id("dataset-validation-box").inner_text()
    check(
        any(k in err_box for k in ("第", "Line", "JSON", "错误", "Error")),
        f"Expected inline line error in dataset validation box, got: {err_box}",
    )

    # Fix -> validate -> save
    editor.fill(starter_val.strip())
    page.get_by_test_id("validate-dataset-btn").click()
    page.wait_for_timeout(250)
    page.get_by_test_id("save-dataset-btn").click()
    page.wait_for_timeout(450)
    snap(page, "10_desktop_1440_learn_dataset_saved")

    # 7. Analytics & Settings (/analytics)
    page.get_by_test_id("nav-analytics").click()
    page.get_by_test_id("analytics-view").wait_for(state="visible", timeout=4000)
    page.wait_for_timeout(200)
    check_no_horizontal_overflow(page, "desktop-1440-analytics")
    snap(page, "11_desktop_1440_analytics")

    # Trigger CSV export download
    with page.expect_download(timeout=5000) as dl_info:
        page.get_by_test_id("export-csv-btn").click()
    download = dl_info.value
    check(download.suggested_filename.endswith(".csv"), f"Unexpected CSV filename: {download.suggested_filename}")

    # Adjust daily cap & save
    cap_input = page.get_by_test_id("daily-cap-input")
    cap_input.fill("120")
    page.get_by_test_id("save-settings-btn").click()
    page.wait_for_timeout(400)

    # 8. Ctrl+K Command Palette open / filter / navigate / immediate Escape
    page.keyboard.press("Control+k")
    palette = page.get_by_test_id("command-palette")
    palette.wait_for(state="visible", timeout=3000)
    page.get_by_test_id("command-palette-input").fill("Tools")
    page.wait_for_timeout(150)
    page.keyboard.press("Enter")
    palette.wait_for(state="hidden", timeout=3000)
    page.get_by_test_id("tools-view").wait_for(state="visible", timeout=3000)

    page.keyboard.press("Control+k")
    palette.wait_for(state="visible", timeout=3000)
    # Press Escape immediately (no wait) to verify window-level Escape handling
    page.keyboard.press("Escape")
    try:
        palette.wait_for(state="hidden", timeout=1500)
    except Exception:
        failures.append(
            "CommandPalette: pressing Escape immediately after Ctrl+K did not close dialog"
        )
        close_btn = palette.locator("button[aria-label='Close command palette']")
        if close_btn.count() > 0:
            close_btn.click()
            palette.wait_for(state="hidden", timeout=2000)

    # 9. Theme toggle (Dark <-> Light) & Language toggle (ZH <-> EN)
    page.get_by_test_id("nav-cockpit").click()
    page.get_by_test_id("cockpit-view").wait_for(state="visible", timeout=3000)

    # Light + ZH
    page.get_by_test_id("theme-toggle").click()
    page.wait_for_timeout(250)
    check("light" in (page.locator("html").get_attribute("class") or ""), "Theme did not toggle to light")
    assert_no_missing_i18n_keys(page, "desktop-1440-cockpit-light-zh")
    snap(page, "12_desktop_1440_cockpit_light_zh")

    # Light + EN
    page.get_by_test_id("lang-toggle").click()
    page.wait_for_timeout(250)
    check("GPU Compute Cockpit" in page.locator("body").inner_text(), "Language did not toggle to EN")
    assert_no_missing_i18n_keys(page, "desktop-1440-cockpit-light-en")
    snap(page, "13_desktop_1440_cockpit_light_en")

    # Dark + EN
    page.get_by_test_id("theme-toggle").click()
    page.wait_for_timeout(250)
    assert_no_missing_i18n_keys(page, "desktop-1440-cockpit-dark-en")
    snap(page, "13b_desktop_1440_cockpit_dark_en")

    # Dark + ZH
    page.get_by_test_id("lang-toggle").click()
    page.wait_for_timeout(250)

    # 10. Emergency Stop All modal -> confirm -> verify stopped (0.00/hr, active 0)
    page.get_by_test_id("emergency-stop-btn").click()
    page.get_by_test_id("emergency-stop-modal").wait_for(state="visible", timeout=3000)
    page.get_by_test_id("confirm-emergency-stop-btn").click()
    page.get_by_test_id("emergency-stop-modal").wait_for(state="hidden", timeout=5000)
    page.wait_for_function(
        """async () => {
            const r = await fetch('/api/v1/state');
            const d = await r.json();
            return d.usage && d.usage.active_assignments === 0 && d.usage.rate_per_hour === 0;
        }""",
        timeout=8000,
    )
    page.wait_for_timeout(300)
    # P1-4 check: stopped Cockpit KPIs must reset to 0% and 0.00 / 0 GB (never stale 3% / 1.8 GB)
    util_text = page.get_by_test_id("kpi-gpu-util").inner_text()
    vram_text = page.get_by_test_id("kpi-vram-used").inner_text()
    check("0%" in util_text or "—" in util_text, f"Stopped Cockpit shows stale GPU util: {util_text}")
    check("0.00" in vram_text or "—" in vram_text, f"Stopped Cockpit shows stale VRAM: {vram_text}")
    # P2-1 check: Toast stack must NOT overlap Refresh button or kpi-est-hours
    overlap = page.evaluate(
        """() => {
            const toast = document.querySelector('[data-testid="toast-stack"]');
            const kpi4 = document.querySelector('[data-testid="kpi-est-hours"]');
            const refreshBtn = document.querySelector('[data-testid="cockpit-refresh-btn"]');
            if (!toast) return null;
            const tr = toast.getBoundingClientRect();
            const hits = (a, b) => b && !(a.right < b.left || a.left > b.right || a.bottom < b.top || a.top > b.bottom);
            return {
                hitsKpi4: hits(tr, kpi4 ? kpi4.getBoundingClientRect() : null),
                hitsRefresh: hits(tr, refreshBtn ? refreshBtn.getBoundingClientRect() : null),
            };
        }"""
    )
    if overlap:
        check(not overlap["hitsRefresh"], "Toast stack overlaps Refresh button")
        check(not overlap["hitsKpi4"], "Toast stack overlaps 4th KPI card")
    snap(page, "14_desktop_1440_cockpit_stopped")

    try:
        inst.assert_clean("desktop-1440x900")
    except AssertionError as exc:
        failures.append(str(exc))


def run_laptop_and_mobile(context: BrowserContext, failures: list[str]) -> None:
    # Laptop 1280x720 (Dark, ZH)
    lap_page = context.new_page()
    lap_inst = InstrumentationLog()
    lap_inst.attach(lap_page)
    lap_page.set_viewport_size({"width": 1280, "height": 720})
    lap_page.goto(BASE_URL, wait_until="domcontentloaded")
    lap_page.get_by_test_id("cockpit-view").wait_for(state="visible", timeout=4000)
    lap_page.locator("text=/24\\d\\d\\.\\d{2}/").first.wait_for(state="visible", timeout=4000)
    try:
        check_no_horizontal_overflow(lap_page, "laptop-1280x720-cockpit")
    except AssertionError as exc:
        failures.append(str(exc))
    snap(lap_page, "15_laptop_1280_cockpit_dark_zh")
    try:
        lap_inst.assert_clean("laptop-1280x720")
    except AssertionError as exc:
        failures.append(str(exc))
    lap_page.close()

    # Mobile 390x844 (Dark, ZH)
    mob_page = context.new_page()
    mob_inst = InstrumentationLog()
    mob_inst.attach(mob_page)
    mob_page.set_viewport_size({"width": 390, "height": 844})
    mob_page.goto(BASE_URL, wait_until="domcontentloaded")
    mob_page.get_by_test_id("cockpit-view").wait_for(state="visible", timeout=4000)
    mob_page.locator("text=/24\\d\\d\\.\\d{2}/").first.wait_for(state="visible", timeout=4000)
    mob_page.get_by_test_id("mobile-bottom-nav").wait_for(state="visible", timeout=3000)

    for nav_id, view_id, shot_name in [
        ("mobile-nav-cockpit", "cockpit-view", "16_mobile_390_cockpit"),
        ("mobile-nav-tools", "tools-view", "17_mobile_390_tools"),
        ("mobile-nav-queue", "queue-view", "18_mobile_390_queue"),
        ("mobile-nav-learn", "learn-view", "19_mobile_390_learn"),
        ("mobile-nav-analytics", "analytics-view", "20_mobile_390_analytics"),
    ]:
        mob_page.get_by_test_id(nav_id).click()
        mob_page.get_by_test_id(view_id).wait_for(state="visible", timeout=4000)
        mob_page.wait_for_timeout(300)
        try:
            check_no_horizontal_overflow(mob_page, shot_name)
        except AssertionError as exc:
            failures.append(str(exc))
        check_mobile_touch_targets(mob_page, shot_name, failures)
        snap(mob_page, shot_name)

    # Also test Mobile Start/Cancel + P1-04(b) complete Start & Stop GPU round-trip on 390x844
    mob_page.get_by_test_id("mobile-nav-cockpit").click()
    mob_page.get_by_test_id("cockpit-view").wait_for(state="visible", timeout=3000)
    mob_page.wait_for_timeout(250)
    mob_page.get_by_test_id("start-gpu-btn").click()
    mob_page.get_by_test_id("start-gpu-modal").wait_for(state="visible", timeout=3000)
    check_mobile_touch_targets(mob_page, "16b_mobile_390_start_modal", failures)
    snap(mob_page, "16b_mobile_390_start_modal")
    mob_page.get_by_test_id("cancel-start-gpu-btn").click()
    mob_page.get_by_test_id("start-gpu-modal").wait_for(state="hidden", timeout=3000)

    # Mobile Start GPU -> Verify Running -> Stop GPU -> Verify Stopped
    mob_page.get_by_test_id("start-gpu-btn").click()
    mob_page.get_by_test_id("start-gpu-modal").wait_for(state="visible", timeout=3000)
    mob_page.get_by_test_id("confirm-start-gpu-btn").click()
    mob_page.get_by_test_id("start-gpu-modal").wait_for(state="hidden", timeout=5000)
    mob_page.get_by_test_id("active-runtime-banner").wait_for(state="visible", timeout=6000)
    mob_page.wait_for_function(
        """async () => {
            const r = await fetch('/api/v1/state');
            const d = await r.json();
            return d.usage && d.usage.active_assignments === 1
                && d.active_session && d.active_session.status === 'RUNNING';
        }""",
        timeout=8000,
    )
    try:
        check_no_horizontal_overflow(mob_page, "mobile-390-running-cockpit")
    except AssertionError as exc:
        failures.append(str(exc))
    check_mobile_touch_targets(mob_page, "mobile-390-running-cockpit", failures)

    mob_page.get_by_test_id("stop-active-session-btn").click()
    mob_page.get_by_test_id("stop-session-modal").wait_for(state="visible", timeout=3000)
    check_mobile_touch_targets(mob_page, "mobile-390-stop-modal", failures)
    mob_page.get_by_test_id("confirm-stop-session-btn").click()
    mob_page.get_by_test_id("stop-session-modal").wait_for(state="hidden", timeout=5000)
    mob_page.get_by_test_id("active-runtime-banner").wait_for(state="hidden", timeout=5000)
    mob_page.wait_for_function(
        """async () => {
            const r = await fetch('/api/v1/state');
            const d = await r.json();
            return d.usage && d.usage.active_assignments === 0 && d.usage.rate_per_hour === 0;
        }""",
        timeout=8000,
    )

    # Also test 360x800 compact mobile viewport
    mob_page.set_viewport_size({"width": 360, "height": 800})
    mob_page.get_by_test_id("mobile-nav-cockpit").click()
    mob_page.get_by_test_id("cockpit-view").wait_for(state="visible", timeout=3000)
    mob_page.wait_for_timeout(250)
    try:
        check_no_horizontal_overflow(mob_page, "21_mobile_360_cockpit")
    except AssertionError as exc:
        failures.append(str(exc))
    check_mobile_touch_targets(mob_page, "21_mobile_360_cockpit", failures)
    snap(mob_page, "21_mobile_360_cockpit")

    try:
        mob_inst.assert_clean("mobile-390x844-and-360x800")
    except AssertionError as exc:
        failures.append(str(exc))
    mob_page.close()


def run_mocked_401_transition_check(context: BrowserContext, failures: list[str]) -> None:
    """Verify transitioning from Cockpit -> HTTP 401 TokenLoginView causes ZERO React hook-order crashes."""
    auth_page = context.new_page()
    page_errors: list[str] = []
    auth_page.on("pageerror", lambda err: page_errors.append(f"pageerror: {err}"))
    auth_page.on(
        "console",
        lambda msg: page_errors.append(f"console.error: {msg.text}")
        if msg.type == "error" and "401" not in msg.text
        else None,
    )

    auth_page.set_viewport_size({"width": 1440, "height": 900})
    auth_page.goto(BASE_URL, wait_until="domcontentloaded")
    auth_page.get_by_test_id("cockpit-view").wait_for(state="visible", timeout=4000)

    # Intercept /api/v1/state to return 401 Unauthorized and trigger refresh
    def _return_401(route):
        route.fulfill(
            status=401,
            content_type="application/json",
            body='{"error":{"code":"unauthenticated","message":"Mocked 401"}}',
        )

    auth_page.route("**/api/v1/state*", _return_401)
    auth_page.get_by_test_id("cockpit-refresh-btn").click()
    auth_page.locator("input[type='password']").first.wait_for(state="visible", timeout=4000)
    auth_page.wait_for_timeout(250)
    snap(auth_page, "22_desktop_1440_mocked_401_login")

    if page_errors:
        failures.append(f"[mocked-401-transition] React/JS errors on 401 transition: {page_errors}")
    auth_page.unroute("**/api/v1/state*")
    auth_page.close()


def run_all() -> None:
    with tempfile.TemporaryDirectory(prefix="colab_e2e_qa_") as tmp:
        tmp_dir = Path(tmp)
        profile_dir = tmp_dir / "chrome_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)

        proc = start_isolated_server(tmp_dir)
        try:
            with sync_playwright() as p:
                context = p.chromium.launch_persistent_context(
                    user_data_dir=str(profile_dir),
                    channel="chrome",
                    headless=True,
                    viewport={"width": 1440, "height": 900},
                    accept_downloads=True,
                    args=["--no-first-run", "--no-default-browser-check"],
                )
                try:
                    failures: list[str] = []
                    page = context.pages[0] if context.pages else context.new_page()
                    inst = InstrumentationLog()
                    inst.attach(page)
                    run_desktop_flows(page, inst, failures)
                    run_laptop_and_mobile(context, failures)
                    run_mocked_401_transition_check(context, failures)
                    assert not failures, "Human E2E defects detected:\n - " + "\n - ".join(failures)
                finally:
                    context.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def test_real_chrome_human_e2e() -> None:
    """Pytest entry point (marker: e2e)."""
    run_all()


if __name__ == "__main__":
    run_all()
    print(f"Real-Chrome Human E2E PASSED! Screenshots saved to {SCREENSHOT_DIR}")

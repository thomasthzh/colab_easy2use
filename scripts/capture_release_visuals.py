#!/usr/bin/env python3
"""Deterministic Mock-Only Release Visual Kit Generator for `docs/assets/` (BP-FE-MIN-02).

Strictly offline mock mode (`COLAB_MOCK_MODE=1`, `1,000.00 CU`, EN locale, zero real GPU allocations,
zero real SMTP sends, zero private identifiers). Generates:
  - 4 crisp 1440x900 PNGs (<= 220,000 B each, 0 PNG ancillary metadata chunks)
  - 2 self-contained vector SVGs (<= 24,000 B each, 0 external URLs / data URIs / scripts)
  - Total `docs/assets/` size strictly <= 1,200,000 B.
"""

from __future__ import annotations

import io
import os
import struct
import sys
import tempfile
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from tests.e2e import launch_browser, run_mock_server  # noqa: E402

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
CRITICAL_AND_TRANSPARENCY_CHUNKS = frozenset({b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"})
MAX_PNG_BYTES = 220_000
MAX_SVG_BYTES = 24_000
MAX_TOTAL_BYTES = 1_200_000


def _strip_png_metadata(raw_png: bytes) -> bytes:
    """Keep strictly critical/palette chunks (IHDR, PLTE, tRNS, IDAT, IEND) -> 0 metadata chunks."""
    if raw_png[:8] != PNG_SIGNATURE:
        raise ValueError("Invalid PNG header")
    out = bytearray(PNG_SIGNATURE)
    pos = 8
    n = len(raw_png)
    while pos + 12 <= n:
        length = struct.unpack(">I", raw_png[pos : pos + 4])[0]
        ctype = raw_png[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if ctype in CRITICAL_AND_TRANSPARENCY_CHUNKS:
            out.extend(raw_png[pos:chunk_end])
        pos = chunk_end
    return bytes(out)


def _save_optimized_clean_png(raw_screenshot: bytes, dest: Path) -> int:
    """Optimize PNG under MAX_PNG_BYTES while keeping 1440x900 crispness and 0 metadata chunks."""
    with Image.open(io.BytesIO(raw_screenshot)) as im:
        rgb = im.convert("RGB")
        # Try lossless RGB first
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", optimize=True, compress_level=9)
        cleaned = _strip_png_metadata(buf.getvalue())
        if len(cleaned) <= MAX_PNG_BYTES:
            dest.write_bytes(cleaned)
            return len(cleaned)

        # Fallback to crisp 256-color adaptive palette (UI screenshots compress ~3-5x with near-lossless sharpness)
        for colors in (256, 192, 128):
            pal = rgb.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            buf = io.BytesIO()
            pal.save(buf, format="PNG", optimize=True, compress_level=9)
            cleaned = _strip_png_metadata(buf.getvalue())
            if len(cleaned) <= MAX_PNG_BYTES:
                dest.write_bytes(cleaned)
                return len(cleaned)

    raise RuntimeError(f"{dest.name} exceeded {MAX_PNG_BYTES} B even after palette optimization ({len(cleaned)} B)")


def _render_architecture_svg(theme: str) -> str:
    dark = theme == "dark"
    bg = "#090A0B" if dark else "#F5F5F3"
    surf = "#111214" if dark else "#FFFFFF"
    elev = "#181A1E" if dark else "#ECECE8"
    border = "#2E3138" if dark else "#D4D7DD"
    ink = "#EDEDEF" if dark else "#121316"
    sub = "#A7ACB6" if dark else "#42464F"
    muted = "#8D94A1" if dark else "#575E69"
    sim = "#B4ACFF" if dark else "#5548B8"
    live = "#22C55E" if dark else "#137333"
    active = "#F97316" if dark else "#B53808"
    accent = "#52B3D0" if dark else "#0E6BA8"
    theme_label = "Dark" if dark else "Light"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 440" width="960" height="440" role="img" aria-labelledby="arch-title arch-desc">
  <title id="arch-title">colab_easy2use v2.1 Architecture ({theme_label})</title>
  <desc id="arch-desc">Self-hosted FastAPI control plane, React 19 zero-CDN workbench, SQLite WAL Schema v3 with integer microCU ledger, 3-loop Watchdog, Marimo 0.26.1 dual-lab ASGI proxy, and loopback SSH tunnel pool.</desc>
  <rect x="0" y="0" width="960" height="440" rx="12" fill="{bg}" stroke="{border}" stroke-width="1.5"/>
  <text x="32" y="42" fill="{ink}" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="18" font-weight="700">colab_easy2use v2.1 — Self-Hosted Control Plane Architecture</text>
  <text x="32" y="64" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12">Understand first. Compute with intent. · Integer uCU · 0-CU Learning Studio · Zero External CDN</text>

  <!-- Layer 1: Browser SPA -->
  <rect x="32" y="86" width="896" height="72" rx="8" fill="{surf}" stroke="{border}" stroke-width="1.2"/>
  <rect x="32" y="86" width="5" height="72" rx="2" fill="{accent}"/>
  <text x="52" y="112" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" font-weight="700">Browser SPA (React 19 + TypeScript + Tailwind v4 · Light/Dark · ZH/EN · Precompressed .br/.gz)</text>
  <text x="52" y="138" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="12">Cockpit (/)  |  0-CU Learn Studio (/learn)  |  Tool Launchpad (/tools)  |  Batch Queue (/queue)  |  Analytics  |  Admin Fleet</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="480" y1="158" x2="480" y2="186" stroke="{muted}" stroke-width="1.5"/>
  <polygon points="474,182 486,182 480,190" fill="{muted}"/>
  <text x="494" y="177" fill="{muted}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">REST / SSE (12s heartbeat, event_epoch) / Pre-Accept Auth WebSocket</text>

  <!-- Layer 2: FastAPI Control Plane -->
  <rect x="32" y="192" width="896" height="122" rx="8" fill="{surf}" stroke="{border}" stroke-width="1.2"/>
  <rect x="32" y="192" width="5" height="122" rx="2" fill="{active}"/>
  <text x="52" y="216" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="14" font-weight="700">FastAPI Control Plane (3-Tier Auth: none | token | forward_auth | plugin v2.0 + CSRF + SecurityHeaders)</text>

  <rect x="52" y="230" width="270" height="68" rx="6" fill="{elev}" stroke="{border}" stroke-width="1"/>
  <text x="64" y="252" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="700">CU Guard &amp; Stop Truthfulness</text>
  <text x="64" y="270" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">Integer uCU Quote &amp; owner_floor_cu</text>
  <text x="64" y="286" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">3-Loop Watchdog · Persistent Stop Lock</text>

  <rect x="338" y="230" width="276" height="68" rx="6" fill="{elev}" stroke="{border}" stroke-width="1"/>
  <text x="350" y="252" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="700">0-CU Compiler &amp; 13-State Queue</text>
  <text x="350" y="270" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">58 Golden Math SSOT (juicer.py)</text>
  <text x="350" y="286" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">Immutable SHA-256 Dataset Snapshots</text>

  <rect x="630" y="230" width="280" height="68" rx="6" fill="{elev}" stroke="{border}" stroke-width="1"/>
  <text x="642" y="252" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="12" font-weight="700">Allowlisted Loopback Proxy</text>
  <text x="642" y="270" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">Per-session pools (20000-29999)</text>
  <text x="642" y="286" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">Zero static fallback · 504/503 taxonomy</text>

  <!-- Arrows 2 -> 3 -->
  <line x1="184" y1="314" x2="184" y2="342" stroke="{muted}" stroke-width="1.5"/>
  <polygon points="178,338 190,338 184,346" fill="{muted}"/>
  <line x1="480" y1="314" x2="480" y2="342" stroke="{muted}" stroke-width="1.5"/>
  <polygon points="474,338 486,338 480,346" fill="{muted}"/>
  <line x1="774" y1="314" x2="774" y2="342" stroke="{muted}" stroke-width="1.5"/>
  <polygon points="768,338 780,338 774,346" fill="{muted}"/>

  <!-- Layer 3: Storage, 0-CU Marimo Labs, Providers -->
  <rect x="32" y="348" width="290" height="68" rx="8" fill="{surf}" stroke="{border}" stroke-width="1.2"/>
  <rect x="32" y="348" width="5" height="68" rx="2" fill="{live}"/>
  <text x="48" y="372" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="700">SQLite WAL Schema v3</text>
  <text x="48" y="392" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">250ms L2 Barrier · Restore Tx Log</text>
  <text x="48" y="407" fill="{muted}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10">60s PASSIVE ckpt · 0 shutdown TRUNCATE</text>

  <rect x="336" y="348" width="288" height="68" rx="8" fill="{surf}" stroke="{border}" stroke-width="1.2"/>
  <rect x="336" y="348" width="5" height="68" rx="2" fill="{sim}"/>
  <text x="352" y="372" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="700">Marimo 0.26.1 Dual Labs (0 CU)</text>
  <text x="352" y="392" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">/marimo/lora &amp; /marimo/diffusion</text>
  <text x="352" y="407" fill="{muted}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10">include_code=False · Origin + /healthz</text>

  <rect x="638" y="348" width="290" height="68" rx="8" fill="{surf}" stroke="{border}" stroke-width="1.2"/>
  <rect x="638" y="348" width="5" height="68" rx="2" fill="{active}"/>
  <text x="654" y="372" fill="{ink}" font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="700">Colab Providers (Mock / CLI)</text>
  <text x="654" y="392" fill="{sub}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="11">MockColabProvider (0 real CU)</text>
  <text x="654" y="407" fill="{muted}" font-family="ui-monospace, SFMono-Regular, Menlo, monospace" font-size="10">CliColabProvider (T4/L4/A100/G4/H100)</text>
</svg>
"""


def main() -> None:
    os.environ["COLAB_MOCK_MODE"] = "1"
    os.environ["COLAB_MAIL_DELIVERY_MODE"] = "sink_only"

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[tuple[str, int]] = []

    # 1) Emit vector architecture SVGs (light + dark)
    for theme in ("light", "dark"):
        svg_path = ASSETS_DIR / f"architecture-{theme}.svg"
        svg_bytes = _render_architecture_svg(theme).encode("utf-8")
        if len(svg_bytes) > MAX_SVG_BYTES:
            raise RuntimeError(f"{svg_path.name} exceeded {MAX_SVG_BYTES} B ({len(svg_bytes)} B)")
        svg_path.write_bytes(svg_bytes)
        results.append((svg_path.name, len(svg_bytes)))

    # 2) Capture deterministic 1440x900 EN mock-only PNGs
    with tempfile.TemporaryDirectory(prefix="colab_release_visuals_") as td:
        with run_mock_server(Path(td), initial_balance=1000.00) as srv:
            with sync_playwright() as p:
                browser = launch_browser(p)
                for theme in ("light", "dark"):
                    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
                    ctx.add_init_script(
                        f"localStorage.setItem('colab_theme', '{theme}'); localStorage.setItem('colab_lang', 'en');"
                    )
                    page = ctx.new_page()
                    page.goto(srv.base_url, wait_until="domcontentloaded")
                    page.get_by_test_id("gpu-selector-panel").wait_for(state="visible", timeout=10000)
                    page.wait_for_timeout(350)
                    cockpit_path = ASSETS_DIR / f"cockpit-{theme}.png"
                    sz = _save_optimized_clean_png(page.screenshot(full_page=False), cockpit_path)
                    results.append((cockpit_path.name, sz))

                    page.get_by_test_id("nav-learn").click()
                    page.get_by_test_id("lora-lab-tab").wait_for(state="visible", timeout=10000)
                    page.wait_for_timeout(350)
                    learn_path = ASSETS_DIR / f"learn-studio-{theme}.png"
                    sz_l = _save_optimized_clean_png(page.screenshot(full_page=False), learn_path)
                    results.append((learn_path.name, sz_l))

                    ctx.close()
                browser.close()

    total_bytes = sum(sz for _, sz in results)
    for name, sz in sorted(results):
        print(f"  {name:28s} {sz:>9,d} B")
    print(f"  {'TOTAL':28s} {total_bytes:>9,d} B (limit {MAX_TOTAL_BYTES:,d} B)")
    if total_bytes > MAX_TOTAL_BYTES:
        raise RuntimeError(f"docs/assets total {total_bytes} B > {MAX_TOTAL_BYTES} B")


if __name__ == "__main__":
    main()

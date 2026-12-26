# `colab_easy2use v2.1` Design System (`DESIGN.md`)

**Visual Identity**: *Swiss Architectural Laboratory Monograph — Precision AI Lab Instrument* — calibrated Warm Lab Paper (`#F5F5F3`, canonical default) and Graphite Charcoal (`#090A0B`) surfaces, 24px micro-dot drafting canvas, corner ticks, Geist monochrome ink primary actions, single-meaning semantic signals, Solid-Cut C-E Core emblem, and strict WCAG 2.2 AA contrast guarantees.

**Single Source of Truth**:
- `frontend/public/assets/design-tokens.css`
- `frontend/public/assets/lab-primitives.css`
- Combined Public CSS gzip budget: **`<= 8,192 B gz`** (target `<= 7,400 B gz`).
- Static distribution contract: fixed-filename `/assets/design-tokens.css`, `/assets/lab-primitives.css`, `/favicon.svg`, `/favicon-32.png`, and `/index.html` MUST be served with `Cache-Control: public, max-age=0, must-revalidate` + encoding-aware strong `ETag` (`"{sha[:20]}-{enc}"`) + `Vary: Accept-Encoding` + RFC 9110 `Accept-Encoding` `q=0` / `406` / weak+multi+`*` `If-None-Match` `304` (never `immutable`; `immutable` is reserved for content-hashed `/assets/*-[hash].*` bundles). Direct `.br`/`.gz` sidecars and dot-segment paths return `404`. Standalone HTML portals inline the same token CSS server-side to eliminate FOUC.

---

## 1. Dual-Theme Surface, Shadow & Ink Palette

All neutral surfaces maintain chroma `C <= 0.010` (zero deep-blue cast, zero radial/linear button gradients, zero backdrop blur / glassmorphism).

| Token | Light (Warm Lab Paper · Default) | Dark (Graphite Charcoal) | Purpose & Verified Contrast |
|---|---|---|---|
| `--bg-canvas` | `#F5F5F3` | `#090A0B` | L0 page canvas + 24px micro-dot SVG grid |
| `--bg-surface` | `#FFFFFF` | `#111214` | L1 primary panel (hairline border + tactile `--panel-shadow`) |
| `--bg-elevated` | `#ECECE8` | `#181A1E` | L2 segmented wells, modals, hover rows |
| `--bg-subtle` | `#E2E2DC` | `#202329` | L3 disabled fills & slider tracks (worst-case contrast baseline) |
| `--border-subtle` | `#E5E6E9` | `rgba(255, 255, 255, 0.08)` | `1px` internal hairlines (Max-Depth = 1) |
| `--border-default` | `#D4D7DD` | `#2E3138` | L1 panel outline & warm laboratory paper hairline |
| `--border-control` | `#676D77` | `#818894` | Inputs/sliders/checkboxes (`4.01:1` / `4.41:1` on `--bg-subtle`; `>= 3.5:1` everywhere) |
| `--text-primary` | `#121316` | `#EDEDEF` | Headings & hero numbers (`18.5:1` / `16.0:1`) |
| `--text-secondary` | `#42464F` | `#A7ACB6` | Body text & table headers (`7.27:1` / `6.91:1` on `--bg-subtle`) |
| `--text-muted` | `#575E69` | `#8D94A1` | Captions & units (`5.03:1` / `5.16:1` on `--bg-subtle`; `>= 4.5:1` everywhere) |
| `--cta-bg` / `--cta-fg` | `#121316` / `#FFFFFF` | `#EDEDEF` / `#090A0B` | Geist monochrome ink primary CTA (`>= 16.8:1`) |
| `--accent-primary` | `#0E6BA8` | `#52B3D0` | Focus rings, selected rails, range thumbs |
| `--panel-shadow` | `0 2px 0 rgba(18, 19, 22, 0.06), 0 1px 2px rgba(18, 19, 22, 0.04)` | `inset 0 1px 0 rgba(255, 255, 255, 0.07), 0 2px 0 rgba(0, 0, 0, 0.35)` | Tactile card-stock / specular bevel elevation (hairline border + corner ticks `8×8px`, `4px` inset, `1.5px` stroke) |

---

## 2. Single-Meaning Semantic Signals, `--ink-*` WCAG & Data Visualization Scales

Each signal token owns **one exclusive semantic meaning** and is paired with shape-coded status icons (`◇` sim / `●` live / `▶` active / `octagon` danger / `△` warn) so all 5 states remain distinguishable in static and grayscale views:

| Token | Light Hex | Dark Hex | Exclusive Meaning & Contrast Gate |
|---|---|---|---|
| `--sig-sim` | `#5548B8` | `#B4ACFF` | 0-CU local simulation / Mock anchor (`◇`) |
| `--sig-live` | `#137333` | `#22C55E` | Safe idle / verified GPU release / ready (`●`, **NEVER active billing**) |
| `--sig-active` | `#B53808` | `#F97316` | Active GPU Compute Unit burn (`▶`, **NEVER approval badges**) |
| `--sig-notice` | `#1D4ED8` | `#60A5FA` | Admin approval queue & non-billing notifications |
| `--sig-warn` | `#925600` | `#F2BC64` | Quota warning / `CLEANUP_PENDING` / stale sensor (`△`) |
| `--sig-danger` | `#B42332` | `#F05D64` | Emergency stop / failure (`octagon`; solid fill `#B42332` / `#C82838` + `#FFFFFF`) |

- **WCAG AA `--ink-*` Calibration** *(all 48/48 composited badge pairs across `canvas`/`surface`/`elevated`/`subtle` in Light & Dark verify `>= 5.31:1`, exceeding both `4.5:1` AA and the `5.0:1` Light `live`/`active` floor)*:

| Badge Foreground Token | Light Hex | Dark Hex | Worst-Case Composited Contrast |
|---|---|---|---|
| `--ink-sim` | `#43389C` | `#C4BDFF` | Light `>= 6.16:1` / Dark `>= 6.81:1` |
| `--ink-live` | `#0D5C28` | `#4ADE80` | Light `>= 5.50:1` / Dark `>= 7.07:1` |
| `--ink-active` | `#932C05` | `#FB923C` | Light `>= 5.31:1` / Dark `>= 5.60:1` |
| `--ink-notice` | `#1740B0` | `#93C5FD` | Light `>= 5.84:1` / Dark `>= 6.74:1` |
| `--ink-warn` | `#774400` | `#F6C978` | Light `>= 5.37:1` / Dark `>= 7.26:1` |
| `--ink-danger` | `#961C29` | `#FF858B` | Light `>= 5.56:1` / Dark `>= 5.56:1` |
- **Discrete 5-Series (`--viz-1..5`)**: colorblind-safe (`>= 5.9:1` light / `>= 8.0:1` dark) paired with pattern/numbering redundancy.
- **Sequential Heatmap (`--heat-1..5`)**: luminance-monotonic under normal vision, protanopia, and deuteranopia.
- **Fixed-Zero Diverging (`--div-neg` / `--div-zero` / `--div-pos`)**: Negative = Orange (`#C2410C` / `#FB923C`), Zero = Neutral (`#F5F5F3` / `#181A1E`), Positive = Blue (`#174F92` / `#67B7FF`).

---

## 3. Canonical Brand Mark — Solid-Cut C-E Core (`24×24` viewBox)

Braun × Bauhaus Solid-Cut C-E Core architectural SVG (zero gradients, zero filters, no `overflow: visible`):

```xml
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="32" height="32" fill="none" aria-hidden="true">
  <path d="M18.53 5.58 A9.6 9.6 0 1 0 18.53 18.42 L15.26 15.48 A5.2 5.2 0 1 1 15.26 8.52 Z" fill="currentColor" />
  <rect x="8.2" y="10.25" width="5.4" height="3.5" rx="1.2" fill="currentColor" />
  <!-- Halo rendered ONLY when size >= 32px (omitted on <32px headers, static status pages, favicon) -->
  <circle class="lab-brand-node-halo" cx="18.8" cy="12" r="3.8" stroke="var(--brand-node, currentColor)" stroke-width="0.8" />
  <circle cx="18.8" cy="12" r="3.1" fill="var(--brand-node, currentColor)" />
</svg>
```

- **Halo Physics & Clearance**: `.lab-brand-node-halo` uses explicit `transform-box: fill-box; transform-origin: center;` with dedicated `@keyframes lab-brand-halo` scaling `1.0 -> 1.10`. Peak outer radius `(3.8 + 0.4) * 1.10 = 4.62 < 4.9546` C-arc clearance — zero overlap with the C-ring across all animation frames.
- **Strict Halo Gating (`>= 32px`)**: Halo renders **only** when `size >= 32px` (Login/TokenLogin hero `32px`). Icons `< 32px` (AppHeader/Admin `26px`, static status pages `24px`, `favicon.svg`, and `/favicon-32.png`) render **0 halo**.
- **Favicon Pair & Theme-Color Meta**: PNG-first `<link rel="icon" type="image/png" sizes="32x32" href="/favicon-32.png">` (4× antialiased supersampled RGBA, `< 1,500 B`, transparent corners `alpha == 0`, `0` PNG metadata chunks) + adaptive `<link rel="icon" type="image/svg+xml" href="/favicon.svg">` + single mutable `<meta name="theme-color" id="lab-theme-color" content="#F5F5F3">` dynamically synced to `#F5F5F3` (light) / `#090A0B` (dark) across SPA, Marimo `html_head.html`, and standalone portals.
- **Transactional Emails**: Plain monospace `[colab_easy2use]` header text inside `560px` HTML `<table>` (`<= 30 KiB`, zero `<svg>` or `<img>`).

---

## 4. Cookie-First Theme & Language Precedence (`SPA` ↔ Standalone Portals)

Identical resolution order across the React SPA, `index.html`, standalone auth/admin/status templates, and backend 503 offline HTML:

1. **Valid Cookie**: `colab_theme` (`light | dark`) and `colab_lang` (`zh | en`) parsed via `document.cookie`.
2. **Valid `localStorage`**: `colab_theme` / `colab_lang` inside an isolated `try/catch` (privacy mode never blocks Cookie read).
3. **Canonical Default**: **`light`** (`#F5F5F3`) and **`zh`** (`zh-CN`). **NEVER** allow `prefers-color-scheme` to override the explicit default.
4. **Write & Sync**: Hydration applies (`data-theme`, `.dark`/`.light`, `style.colorScheme`, `lang`) without writing; **only explicit user toggle** writes Cookie (`Path=/; Max-Age=31536000; SameSite=Lax`, plus `; Secure` on `https:`) and `localStorage`. Cross-tab sync listens to `storage`, `pageshow`, and `visibilitychange`.
5. **Proxy Isolation**: Reverse proxies strip `colab_theme` and `colab_lang` from upstream `Cookie` and `Set-Cookie` headers.

---

## 5. Typography, Spatial Rhythm, Dual-State Mobile Shell (`108/156px`) & Motion

- **Three Channels (Zero External CDN)**:
  1. **UI Sans (`--font-sans`)**: local Inter + CJK system fallback; `14px / 1.58` body; minimum readable text `12px` (including `<640px` topology node labels rendered in HTML); mobile inputs `>= 16px`.
  2. **Tabular Numerals (`.lab-tabular`)**: `font-variant-numeric: tabular-nums lining-nums`; unknown/null metrics render `—` (never fake `0.00`); no `0.72em` decimal shrinking.
  3. **Technical Mono (`.lab-mono` in `@layer utilities`)**: JetBrains Mono + monospace fallback for IDs, JSONL, logs, keycaps, and OTPs.
- **Strict Z-Index Ladder**: `--z-header: 30` < `--z-dock: 35` < `--z-drawer: 40` < `--z-toast: 45` < `--z-modal: 50` < `--z-sheet: 55` < `--z-palette: 60`.
- **Dual-State Mobile Base Shell** (excluding non-zero system `env(safe-area-inset-*)`; never compress tap targets to hit raw px):
  - **Idle Fixed Shell**: **`108px`** (`52px` AppHeader + `56px` BottomDock: `repeat(4, minmax(0,1fr))` for authorized admins with `capabilities.stop_all_gpu === true`, `repeat(3, minmax(0,1fr))` for non-admin users).
  - **Active / Stopping / Cleanup Fixed Shell**: **`156px`** (`108px` + exact `48px` 2-row `LiveBillingBar` with explicit `>= 44×44px` Stop button -> `<BottomSheet>` slide/confirm in **2 taps** -> backend `VERIFIED_STOPPED`).
  - **Viewport Hard Gate**: `0px` horizontal overflow across `1280×720`, `1440×900`, `320×568`, `360×800`, `390×844`, `430×932`, and landscape `844×390`; `>= 44×44px` tap targets; `:root --shell-bottom` drives `TerminalDrawer` anchoring above `LiveBillingBar`/`BottomDock` with safe-area insets.
- **Motion & A11y**: `--dur-instant: 0ms`, `--dur-micro: 100ms`, `--dur-ui: 140ms`, `--dur-panel: 180ms`, `cubic-bezier(0.2, 0, 0, 1)`. `@media (prefers-reduced-motion: reduce)` collapses transitions/animations (including `.lab-btn:active`, `.lab-seg`); `@media (forced-colors: active)` preserves system borders and focus outlines.

---

## 6. v2.1 Changelog

- Replaced legacy C-Gate wireframe mark with canonical **Solid-Cut C-E Core** (`r=3.8, stroke-width=0.8` halo strictly on `size >= 32px`, peak `4.62 < 4.9546`) and PNG-first `/favicon-32.png` + single mutable `<meta name="theme-color" id="lab-theme-color">`.
- Locked **Cookie-First** (`colab_theme`/`colab_lang`) precedence across SPA, Marimo labs, standalone portals, and 503 offline HTML.
- Calibrated `--ink-*` tokens for **Light live/active `>= 5.0:1`** and **48/48 badge pairs `>= 4.5:1`** with grayscale shape redundancy.
- Standardized **108/156px** base mobile shell (`repeat(4, minmax(0,1fr))` admin / `repeat(3, minmax(0,1fr))` user BottomDock, `48px` 2-row `LiveBillingBar`, `:root --shell-bottom` `TerminalDrawer` clamp), `<640px` HTML topology labels (`>= 12px`), and `.lab-mono` in `@layer utilities`.

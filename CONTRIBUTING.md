# Contributing to `colab_easy2use`

Thank you for helping improve `colab_easy2use`! Before making changes, please read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`DESIGN.md`](DESIGN.md) — they are the canonical contracts for Schema v3, REST/SSE/WebSocket endpoints, authentication boundaries, Compute Unit (CU) safety invariants, and the Precision AI Lab Instrument design system.

---

## 1. Local Development Setup

### Prerequisites
- **Python 3.12+**
- **Node.js 22+** and `npm`
- **Chromium / Google Chrome** (optional, required only for Playwright E2E tests)

### Backend Setup
```bash
# Recommended: locked uv environment (includes brotli for .br hygiene & playwright/Pillow for E2E)
uv sync --frozen --extra dev --extra e2e

# Lightweight dev environment (without Playwright/Pillow E2E dependencies)
uv sync --frozen --extra dev

# Or with pip:
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
pip install -e ".[dev,e2e]"
```

### Frontend Setup
```bash
cd frontend
npm ci --ignore-scripts
npm run typecheck     # strict tsc --noEmit
npm test              # Vitest (58 Golden Math + admission + async/modal contracts)
npm run build:budget  # emits to backend/colab_easy2use/static_dist/ and checks formal manifest-closure budget gates
```

For hot-reload frontend development while running the backend in mock mode:
```bash
# Terminal 1 (Backend, 0 real CU, isolated mock DB)
colab-easy2use serve --mock --reload

# Terminal 2 (Frontend Vite dev server proxying /api -> 127.0.0.1:8000)
cd frontend && npm run dev
```

---

## 2. Zero-CU Testing Workflow

**Never run automated tests against real Google Colab Compute Units.** All test suites force `COLAB_MOCK_MODE=1` and isolated temporary SQLite databases.

```bash
# Run full non-E2E backend unit, hygiene, security/auth, CU-safety, Marimo parity, and 58 Golden Math tests
COLAB_MOCK_MODE=1 COLAB_MAIL_DELIVERY_MODE=sink_only pytest tests --ignore=tests/e2e -m "not e2e" -q

# Run targeted suites
pytest -q tests/test_hygiene.py
pytest -q tests/test_golden_math.py tests/test_marimo_math_parity.py tests/test_notebook_parity.py
pytest -q tests/test_proxy_sse_rfc9110.py tests/test_security_auth.py tests/test_cu_safety.py

# Run Playwright Chromium E2E suites (requires --extra e2e)
COLAB_MOCK_MODE=1 COLAB_MAIL_DELIVERY_MODE=sink_only pytest tests/e2e/test_zero_cu_iron_law.py tests/e2e/test_caching_security_rbac.py tests/e2e/test_layout_geometry_contrast.py -v

# Regenerate mock-only docs/assets/ release screenshots & architecture SVGs (0 real CU)
COLAB_MOCK_MODE=1 python scripts/capture_release_visuals.py

# Run frontend typecheck, Vitest, and formal manifest-closure bundle budget gates
(cd frontend && npm run typecheck && npm test && npm run build:budget)
```

---

## 3. Non-Negotiable Pull Request Invariants

Every pull request is reviewed against the following hard gates:

1. **Zero Secrets or Personal Data**: Never commit personal domains, usernames, IP addresses, OAuth tokens, API keys, cookies, or private authentication/QR flows. Keep private auth integrations external via `COLAB_AUTH_MODE=plugin` (see [`docs/AUTH_PLUGIN.md`](docs/AUTH_PLUGIN.md)).
2. **Zero Auto-Start GPU on Boot**: Startup may only reconcile existing provider state; paid GPU allocation requires explicit confirmation (`confirmed: true`), integer μCU quote preconditions, atomic SQLite `BEGIN IMMEDIATE` reservation, and a healthy 3-loop Watchdog gate (`/health/protection`).
3. **Stop Truthfulness & Recovery Integrity**: Preserve canonical `StopOperation` DTO semantics (never coerce unknown `cleanup_pending_count` to `0`), crash-consistent restore transaction logs, and Schema v3 migration/rollback invariants.
4. **Security Boundaries**: Preserve 3-tier auth (Anonymous Public / Optional-Auth `/health/protection` / Mandatory-Auth), pre-accept WebSocket auth (`4401`/`4403`), CSRF origin checks on cookie writes, loopback-only reverse proxy with zero static fallback on unbound GPU tools, and `observability/redact.py` redaction.
5. **Frontend Quality, Budgets & Zero CDN**:
   - Never add external CDN fonts, scripts, analytics, or remote image dependencies.
   - Never weaken `frontend/scripts/check-budget.mjs` (formal manifest-closure `I_l` / `L_l` / sidecar parity gates must pass 100%).
   - Maintain complete **ZH / EN** parity, **Cookie-First** `light/dark` theme precedence, WCAG AA (`>= 5.0:1` Light live/active, `48/48 >= 4.5:1`), and mobile `108/156px` base shell (`0px` overflow across `1280×720`, `1440×900`, `320×568`, `360×800`, `390×844`, `430×932`, and `844×390`).
6. **Clean Formatting & Strict Typing**: Backend uses `from __future__ import annotations` and full type annotations; frontend passes `npm run typecheck` with zero errors.

---

## 4. Submitting a Pull Request

1. Fork the repository and create a focused branch (`feat/...`, `fix/...`, `docs/...`).
2. Keep changes scoped and include deterministic tests covering new behavior or bug fixes.
3. Run `pytest -q`, `npm run typecheck`, `npm test`, and `npm run build:budget` locally before opening a PR.
4. Summarize the change, its CU-safety or security impact (if any), and verification results.

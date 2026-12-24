# Contributing to `colab_easy2use`

Thank you for helping improve `colab_easy2use`! Before making changes, please read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — it is the canonical contract for the database schema, REST/SSE/WebSocket endpoints, authentication boundaries, and Compute Unit (CU) safety invariants.

---

## 1. Local Development Setup

### Prerequisites
- **Python 3.11+**
- **Node.js 22+** and `npm`
- **Google Chrome** (optional, required only for real-Chrome Playwright E2E tests)

### Backend Setup
```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

### Frontend Setup
```bash
cd frontend
npm ci
npm run typecheck   # strict tsc --noEmit
npm run build       # emits to backend/colab_easy2use/static_dist/
```

For hot-reload frontend development while running the backend in mock mode:
```bash
# Terminal 1 (Backend, 0 real CU)
colab-easy2use serve --mock --reload

# Terminal 2 (Frontend Vite dev server proxying /api -> 127.0.0.1:8000)
cd frontend && npm run dev
```

---

## 2. Zero-CU Testing Workflow

**Never run automated tests against real Google Colab Compute Units.** All test suites force `COLAB_MOCK_MODE=1` and isolated temporary SQLite databases.

```bash
# Run full unit, hygiene, security/auth, and CU-safety test suite
pytest -q

# Run specific test groups
pytest -q tests/test_hygiene.py
pytest -q tests/test_security_auth.py
pytest -q tests/test_cu_safety.py

# Run frontend static typecheck + production bundle build
(cd frontend && npm run typecheck && npm run build)

# Run real-Chrome human-perspective Playwright E2E from repo root (launches mock server on 127.0.0.1:18999)
python tests/e2e_human_chrome.py
```

---

## 3. Non-Negotiable Pull Request Invariants

Every pull request is reviewed against the following hard gates:

1. **Zero Secrets or Personal Data:** Never commit personal domains, usernames, IP addresses, OAuth tokens, API keys, cookies, or private authentication/QR flows. Keep private auth integrations external via `COLAB_AUTH_MODE=plugin` (see [`docs/AUTH_PLUGIN.md`](docs/AUTH_PLUGIN.md)).
2. **Zero Auto-Start GPU on Boot:** Startup may only reconcile existing provider state; paid GPU allocation must require explicit user confirmation (`confirmed: true`) and atomic budget validation.
3. **Budget & Concurrency Safety:** Preserve SQLite WAL + `BEGIN IMMEDIATE` budget reservations, `Idempotency-Key` deduplication, bounded `503` fallback retries (0 retries on `401/403`/config errors), and dual-signal watchdog veto checks.
4. **Security Boundaries:** Enforce auth before WebSocket `accept()` (`4401`/`4403`), restrict reverse proxies to allowlisted loopback ports with traversal checks, and preserve the standard JSON error envelope `{ "error": { "code", "message", "details" }, "request_id" }`.
5. **Frontend Quality & Zero CDN:**
   - Do **not** add external CDN fonts, scripts, analytics, or remote image dependencies.
   - Do **not** use `window.alert()`, `window.confirm()`, or `window.prompt()` — use accessible custom modals and toasts.
   - Maintain complete **ZH / EN** parity in `frontend/src/i18n.ts` and verify both **Dark / Light** themes and mobile viewports (`390x844`, zero horizontal overflow).
6. **Clean Formatting & Strict Typing:** Backend code should use type annotations and `from __future__ import annotations`; frontend code must pass `npm run typecheck` with zero errors.

---

## 4. Submitting a Pull Request

1. Fork the repository and create a focused branch (`feat/...`, `fix/...`, `docs/...`).
2. Keep changes scoped and include tests covering new behavior or bug fixes.
3. Run `pytest -q`, `npm run typecheck`, and `npm run build` locally before pushing.
4. Open a PR summarizing the change, its CU-safety or security impact (if any), and verification results.

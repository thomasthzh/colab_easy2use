# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `2.1.x` | Yes |
| `< 2.1.0` | No (upgrade to `2.1.x`) |

## Security Architecture & Boundaries

`colab_easy2use` is designed for self-hosted deployments with defense-in-depth defaults:

1. **Three-Tier Auth & Pre-Accept WebSocket Guard**:
   - Anonymous public endpoints are strictly limited to `/health/live`, `/health/ready`, exact static assets, and explicit login/logout routes.
   - `/health/protection` enforces `admin OR direct loopback` (any forwarding header such as `X-Forwarded-For`, `X-Real-IP`, `Forwarded`, `Via`, or `CF-Connecting-IP` denies anonymous access with `403`).
   - Protected WebSocket endpoints authenticate before `accept()` (`4401` / `4403`).
   - Cookie-authenticated state mutations enforce CSRF origin checks (`403 csrf_origin_missing`).
2. **External Pluggable Auth**:
   - Organization-specific SSO, OIDC, passkey, or QR login logic is kept completely outside this open-source repository via `COLAB_AUTH_MODE=plugin` (`docs/AUTH_PLUGIN.md`).
3. **Zero External CDN & Strict CSP**:
   - All frontend scripts, styles, fonts, and icons are bundled locally; `SecurityHeadersMiddleware` emits `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, zero-CDN `CSP`, and HTTPS `HSTS`.
4. **Loopback-Only Reverse Proxy & Cookie Isolation**:
   - Proxied tools bind strictly to per-session loopback ports (`20000-29999`; read-only Marimo labs on loopback `18781`) with zero static loopback fallback on unbound GPU tools (`503` / WS `1013`).
   - Authentication and portal preference cookies (`colab_easy2use_session`, `colab_theme`, `colab_lang`, `__Host-*`, `__Secure-*`) are stripped bidirectionally.
5. **Compute-Unit Safety & Redaction**:
   - Non-admin responses never expose shared account balances, `owner_floor_cu`, or emergency stop lock diagnostics.
   - All error logs and diagnostic responses pass through recursive `observability/redact.py`.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

1. Use GitHub's **Private Vulnerability Reporting** ("Report a vulnerability" in the repository Security tab), or contact the repository maintainers privately.
2. Include a clear description of the impact, reproduction steps in `COLAB_MOCK_MODE=1`, and any affected endpoint or configuration.
3. Avoid testing against live Google Colab Compute Units or third-party infrastructure; all security reproductions should run locally in deterministic mock mode (`COLAB_MOCK_MODE=1`).

We aim to acknowledge reports within 72 hours and publish a coordinated fix and advisory once verified.

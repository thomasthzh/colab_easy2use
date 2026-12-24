from __future__ import annotations

import argparse
import os
import sys

import uvicorn

from .config import load_settings

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _allow_insecure_bind() -> bool:
    return os.environ.get("COLAB_ALLOW_INSECURE_BIND", "").strip().lower() in {"1", "true", "yes"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-easy2use",
        description="Self-hosted visual control plane, 0-CU AI learning studio, and Compute Unit juicer for Google Colab.",
    )
    sub = parser.add_subparsers(dest="command")

    serve_cmd = sub.add_parser("serve", help="Start the colab_easy2use HTTP/WS server")
    serve_cmd.add_argument("--host", default=None, help="Bind host (defaults to COLAB_HOST or 127.0.0.1 in auth=none)")
    serve_cmd.add_argument("--port", type=int, default=None, help="Bind port (defaults to COLAB_PORT or 8000)")
    serve_cmd.add_argument("--mock", action="store_true", help="Enable COLAB_MOCK_MODE=1 (zero real Colab CU)")
    serve_cmd.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for local development")
    serve_cmd.add_argument("--log-level", default="info", help="Uvicorn log level")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in (None, "serve"):
        if getattr(args, "mock", False):
            os.environ["COLAB_MOCK_MODE"] = "1"
        settings = load_settings()
        host = getattr(args, "host", None) or settings.host
        port = getattr(args, "port", None) or settings.port
        reload_flag = bool(getattr(args, "reload", False))
        log_level = getattr(args, "log_level", "info")

        if settings.auth_mode == "none" and host not in _LOOPBACK_HOSTS:
            if not _allow_insecure_bind():
                print(
                    f"[colab-easy2use] ERROR: Refusing to bind {host}:{port} with COLAB_AUTH_MODE=none. "
                    "Configure COLAB_AUTH_MODE=token|forward_auth|plugin, bind to 127.0.0.1, or set "
                    "COLAB_ALLOW_INSECURE_BIND=1 for an isolated container/dev network.",
                    file=sys.stderr,
                    flush=True,
                )
                return 2
            print(
                f"[colab-easy2use] WARNING: Binding to {host}:{port} with COLAB_AUTH_MODE=none "
                "(COLAB_ALLOW_INSECURE_BIND=1). Do not expose directly to untrusted networks.",
                file=sys.stderr,
                flush=True,
            )

        # Disable Uvicorn proxy_headers rewriting so raw transport peer IP is preserved
        # for ForwardAuthBackend CIDR enforcement (prevents X-Forwarded-For spoofing).
        uvicorn.run(
            "colab_easy2use.main:create_app",
            factory=True,
            host=host,
            port=port,
            reload=reload_flag,
            log_level=log_level,
            proxy_headers=False,
        )
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

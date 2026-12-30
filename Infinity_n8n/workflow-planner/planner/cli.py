"""The `planner` command: start the planner's socket server.

    planner                  # on PLANNER_HOST:PLANNER_PORT, 127.0.0.1:8001 by default
    planner --port 8011
    planner --reload         # restart when the code changes, for development
    python -m planner        # the same, without installing the command

It serves the same app as ``uvicorn planner.main:app --port 8001``. Every
other setting comes from the PLANNER_* environment variables or a .env file
(see planner/config.py).
"""

from __future__ import annotations

import argparse

from planner.config import get_settings


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        prog="planner", description="Start the planner's socket server."
    )
    parser.add_argument(
        "--host",
        default=settings.host,
        help=f"Address to listen on (default {settings.host}, from PLANNER_HOST)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=settings.port,
        help=(
            f"Port to listen on (default {settings.port}, from PLANNER_PORT). The "
            "built page served on another port also needs that address in "
            "PLANNER_CORS_ORIGINS."
        ),
    )
    parser.add_argument(
        "--reload", action="store_true", help="Restart when the code changes (development only)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    import uvicorn  # noqa: PLC0415  (needed to serve, not to print --help)

    # An import string rather than the app object: --reload needs one, and it
    # leaves loading the app, and the manifest it reads, to uvicorn.
    uvicorn.run("planner.main:app", host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

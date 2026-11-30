"""Backward-compatible entry point for the results web server."""

from results_web.server import *  # noqa: F403
from results_web.server import main


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line entry point for cgfd2d."""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    from .config import load_config
    from .solver import run_simulation

    parser = argparse.ArgumentParser(
        prog="cgfd2d",
        description="Run the 2D curvilinear-grid elastic FD simulation.",
    )
    parser.add_argument(
        "config", nargs="?", help="Path to JSON configuration file"
    )
    parser.add_argument(
        "--verbose",
        "-v",
        type=int,
        default=1,
        metavar="LEVEL",
        help=(
            "Progress verbosity level (default: 1; >100 detailed; "
            ">1000 diagnostics)"
        ),
    )
    args = parser.parse_args(argv)
    if not args.config:
        parser.error("the following arguments are required: config")
    try:
        cfg = load_config(args.config)
    except Exception as exc:
        print(f"cgfd2d: error: {exc}", file=sys.stderr)
        return 1
    try:
        run_simulation(cfg, verbose=args.verbose)
    except Exception as exc:
        print(f"cgfd2d: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

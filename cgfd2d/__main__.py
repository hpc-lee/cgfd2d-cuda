"""Command-line entry point: python -m cgfd2d <config.json>."""

from __future__ import annotations

import argparse
import sys

from .solver import run_from_config_file


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cgfd2d",
        description="Run the 2D curvilinear-grid elastic FD simulation.",
    )
    parser.add_argument("config", help="Path to JSON configuration file")
    parser.add_argument(
        "--quiet", action="store_true", help="Suppress progress messages"
    )
    args = parser.parse_args(argv)
    run_from_config_file(args.config, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())

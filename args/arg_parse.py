"""Parse common options while preserving arguments for the native runner."""

import argparse
from pathlib import Path
import sys


def parse_args(argv=None):
    """Return the parser, common options and untouched arguments after --."""
    argv = list(sys.argv[1:] if argv is None else argv)
    native_args = []

    if "--" in argv:
        boundary = argv.index("--")
        argv, native_args = argv[:boundary], argv[boundary + 1:]

    parser = argparse.ArgumentParser(
        description="Launch preserved research implementations in their own environments and cwd."
    )

    parser.add_argument("action", choices=["train", "generate", "evaluate"])
    parser.add_argument("--model", choices=["zeroscope", "cogvideox"], required=True)

    parser.add_argument(
        "--config",
        type=Path,
        help="Native configuration; relative to your current directory",
    )

    parser.add_argument(
        "--runtime",
        type=Path,
        help="Local JSON with per-model Python paths and environment",
    )
    parser.add_argument(
        "--evaluator",
        choices=["action-binding", "viclip", "v2vbench"],
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print command and cwd without invoking the source runner",
    )

    args = parser.parse_args(argv)
    return parser, args, native_args

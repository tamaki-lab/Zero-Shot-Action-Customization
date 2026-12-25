"""Prepare a byte-preserving action directory from an explicit selection JSON."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from zsac_common.data import stage_selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--file-mode', type=lambda text: int(text, 8), default=0o600, help='Permissions for newly staged files; e.g. 0644 for shared read access')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(stage_selection(args.config, args.output, dry_run=args.dry_run, file_mode=args.file_mode), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()

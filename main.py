"""Launch preserved research implementations in their own environments and cwd."""

import json
import subprocess

from args import parse_args
from launcher import make_launch


def main(argv=None):
    parser, args, native_args = parse_args(argv)

    try:
        command, cwd, env = make_launch(args, native_args)

        if args.dry_run:
            print(json.dumps({"command": command, "cwd": str(cwd)}, indent=2))
            return 0

        completed = subprocess.run(command, cwd=cwd, env=env, check=False)
        return_code = completed.returncode

        # Preserve shell-style exit codes when the child is terminated by a signal.
        return return_code if return_code >= 0 else 128 - return_code

    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())

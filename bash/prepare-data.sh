#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${ZSAC_PYTHON:-python3}" "$ROOT/tools/prepare_data.py" "$@"

#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
python3 -S -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ is required"'
exec python3 -S -u run_all.py "$@"

#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
PYTHON=${PYTHON:-python3}
"$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10 (or set PYTHON=/path/to/python3.10)."'
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --upgrade pip 'setuptools<70' wheel
.venv/bin/python -m pip install torch==2.1.2
.venv/bin/python -m pip install -r requirements.txt

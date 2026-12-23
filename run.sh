#!/usr/bin/env bash
# Runs a script of this repository, e.g.  ./run.sh run_controls.py folded --quick
# Uses .venv in the repository unless PYTHON is set.
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-$here/.venv/bin/python}"
export OPENBLAS_NUM_THREADS=8
cd "$here" && exec "$py" "$@"

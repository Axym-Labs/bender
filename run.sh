#!/usr/bin/env bash
# Runs a script of this repository, e.g.  ./run.sh run_controls.py folded --quick
# Uses .venv in the repository unless PYTHON is set. BLAS is held to one thread because the code
# runs its own threads and slows down badly otherwise.
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-$here/.venv/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$here" && exec "$py" "$@"

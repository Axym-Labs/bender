#!/usr/bin/env bash
# Run an experiment, a baseline or a Python utility with the project environment.
# Uses .venv in the repository unless PYTHON is set.
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-$here/.venv/bin/python}"
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$("$py" -c 'import site; print(site.getsitepackages()[0])')/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"   # for convolutions
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
cd "$here" || exit 1
case "${1:-}" in
    "" ) set -- -m experiments --help ;;
    -h|--help ) set -- -m experiments "$@" ;;
    -*|*.py ) ;;  # Python options, external research scripts and test runners
    * ) set -- -m experiments "$@" ;;
esac
exec "$py" -u -W ignore "$@"

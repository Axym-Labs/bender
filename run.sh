#!/usr/bin/env bash
# Runs a script of this repository, e.g.  ./run.sh run_controls.py folded --quick
# Uses .venv in the repository unless PYTHON is set.
here="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-$here/.venv/bin/python}"
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export LD_LIBRARY_PATH="$("$py" -c 'import site; print(site.getsitepackages()[0])')/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"   # for convolutions
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
cd "$here" && exec "$py" -W ignore "$@"

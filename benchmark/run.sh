#!/bin/bash
# Invoke from benchmark/ with a Python 3.12 environment containing requirements.txt.
set -euo pipefail
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results
bash fetch.sh
python prepare.py
python priors.py
python train.py validation --workers "${WORKERS:-7}"
python evolve.py
python sensitivity.py
python -m unittest -v test_benchmark.py
python train.py refit --workers "${WORKERS:-7}"
python analyze.py
python diagnostics.py
python architecture.py
python figure.py

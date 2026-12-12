#!/bin/bash
# Run from benchmark/native using the pinned parent environment.
set -euo pipefail
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p .work results
(
    cd ..
    bash fetch.sh
    python prepare.py
)
(
    cd .work
    while read -r hash file; do
        if [[ "$file" == ml-1m.zip ]]; then
            url="https://files.grouplens.org/datasets/movielens/ml-1m.zip"
        else
            url="https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/$file"
        fi
        if ! echo "$hash  $file" | sha256sum --status -c -; then
            curl -fsSL --retry 3 "$url" -o "$file"
        fi
    done < ../auxiliary.sha256
    sha256sum -c ../auxiliary.sha256
)
python auxiliary.py
python pilot.py

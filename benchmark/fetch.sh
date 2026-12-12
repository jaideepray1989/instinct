#!/bin/bash
set -eu
mkdir -p .work/{coder,encoder}
cd .work
while read -r hash file; do
  case "$file" in
    coder/*) url="https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct/resolve/ea3f2471cf1b1f0db85067f1ef93848e38e88c25/${file#coder/}";;
    encoder/*) url="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/${file#encoder/}";;
    ml-100k.zip) url="https://files.grouplens.org/datasets/movielens/ml-100k.zip";;
    *) url="https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/$file";;
  esac
  if ! echo "$hash  $file" | sha256sum --status -c -; then
    curl -fsSL --retry 3 "$url" -o "$file"
  fi
done < ../inputs.sha256
sha256sum -c ../inputs.sha256

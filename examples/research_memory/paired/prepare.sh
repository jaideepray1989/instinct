set -eu
for d in 1 2 3; do
 for a in B C D; do
  python reader.py "$a$d" prepare
 done
done

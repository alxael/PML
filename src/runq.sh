#!/usr/bin/env bash
# Run every non-empty, non-comment line of a queue file as `python src/train.py <line>`, sequentially.
# usage: bash src/runq.sh queues/xyz.txt
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/logs
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  name=$(sed -E 's/.*--name ([^ ]+).*/\1/' <<< "$line")
  echo "=== $(date +%H:%M:%S) start $name"
  python src/train.py $line > "results/logs/$name.log" 2>&1
  grep SUMMARY "results/logs/$name.log" || tail -5 "results/logs/$name.log"
done < "$1"
echo "=== QUEUE DONE $(date +%H:%M:%S)"

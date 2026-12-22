#!/usr/bin/env bash
# Wait until process $1 exits, then run queue $2.
cd "$(dirname "$0")/.." || exit 1
while kill -0 "$1" 2> /dev/null; do sleep 10; done
exec bash src/runq.sh "$2"

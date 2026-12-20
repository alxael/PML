#!/usr/bin/env bash
# Wait until the queue $1 is no longer running, then run queue $2.
# usage: setsid nohup bash src/after.sh queues/q05.txt queues/q06.txt > results/logs_q06.txt 2>&1 < /dev/null &
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "runq.sh $1" > /dev/null; do sleep 15; done
exec bash src/runq.sh "$2"

#!/bin/sh
# start the tool servers of the given sessions and wait until they are ready
cd /home/claude/zoo; for r in "$@"; do nohup nice -n 5 python3 serve14.py $r > blind14runs/server_$r.txt 2>&1 & done
for r in "$@"; do for i in $(seq 1 240); do grep -q ready blind14runs/server_$r.txt && break; sleep 1; done; echo "$r $(tail -1 blind14runs/server_$r.txt)"; done

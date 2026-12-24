#!/bin/sh
# start the servers of one wave
cd /home/claude/zoo; for r in "$@"; do nohup python3 serve7.py $r > blind7runs/srv_$r.log 2>&1 & echo "$(date +%s) start $r" >> blind7runs/waves.txt; done
for i in $(seq 1 90); do n=0; for r in "$@"; do grep -q ready blind7runs/srv_$r.log && n=$((n+1)); done; [ $n -eq $# ] && break; sleep 2; done; echo ready $n of $#; for r in "$@"; do grep -v -i warn blind7runs/srv_$r.log | tail -n 1; done

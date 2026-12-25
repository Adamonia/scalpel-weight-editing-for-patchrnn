#!/bin/sh
# wait until at most $1 of the listed sessions are open
cd /home/claude/zoo; k=$1; shift
for i in $(seq 1 56); do n=0; for r in "$@"; do [ -f blind14runs/$r/FINAL.json ] || n=$((n+1)); done; [ $n -le $k ] && break; sleep 10; done
for r in "$@"; do [ -f blind14runs/$r/FINAL.json ] && echo "$r ended" || echo "$r open, calls $(wc -l < blind14runs/log_$r.jsonl)"; done; free -m | sed -n 2p; grep -v -i warn lmtrain.log

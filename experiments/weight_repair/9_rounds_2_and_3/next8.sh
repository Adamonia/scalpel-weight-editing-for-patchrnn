#!/bin/sh
# wait until at most $1 of the started runs are open, then start the servers of the next runs
cd /home/claude/zoo; k=$1; shift
for i in $(seq 1 55); do n=0; for r in $(cut -d' ' -f3 blind8runs/waves.txt 2>/dev/null | sort -u); do [ -f blind8runs/${r}_end.json ] || n=$((n+1)); done; [ $n -le $k ] && break; sleep 10; done
echo "open: $(for r in $(cut -d' ' -f3 blind8runs/waves.txt 2>/dev/null | sort -u); do [ -f blind8runs/${r}_end.json ] || echo $r:$(wc -l < blind8runs/log_$r.jsonl); done | tr '\n' ' ') | ended: $(ls blind8runs/*_end.json 2>/dev/null | wc -l)"
[ $# -gt 0 ] && ./wave8.sh "$@" | head -1; free -m | sed -n 2p | cut -c1-80

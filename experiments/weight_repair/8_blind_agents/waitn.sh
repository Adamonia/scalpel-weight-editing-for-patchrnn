#!/bin/sh
# wait until the named runs have ended (or time is over)
cd /home/claude/zoo; for i in $(seq 1 56); do n=0; for r in "$@"; do [ -f blind7runs/${r}_end.json ] && n=$((n+1)); done; [ $n -eq $# ] && break; sleep 10; done
for r in "$@"; do if [ -f blind7runs/${r}_end.json ]; then echo "$r ended: $(grep '"check"\|"commit"' blind7runs/log_$r.jsonl | tail -n 1 | cut -c1-330)"; else echo "$r running: $(wc -l < blind7runs/log_$r.jsonl) calls, $(tail -n 1 blind7runs/log_$r.jsonl | cut -c1-200)"; fi; done; free -m | sed -n 2p

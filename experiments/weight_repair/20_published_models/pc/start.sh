#!/bin/bash
# Study 20: prepares the offline sessions in WSL and runs them. Everything is made in ~/r8; results go to the folder of this script.
HERE=$(cd "$(dirname "$0")" && pwd); W=$HOME/r8; V=$HOME/scalpel_check/venv; export PATH=$V/bin:$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin; exec > >(tee -a "$HERE/log.txt") 2>&1
echo "== $(date) $(nproc) processors, $(free -g | awk '/Mem/{print $2}') GB"; mkdir -p "$W" "$HERE/out"
[ -f "$HERE/pack.tar.gz" ] && tar xzf "$HERE/pack.tar.gz" -C "$W"
cd "$W"; export PYTHONPATH=$W/tool_src
"$V/bin/python" -c "import safetensors" 2>/dev/null || { if "$V/bin/python" -m pip --version >/dev/null 2>&1; then "$V/bin/python" -m pip install -q safetensors packaging; else uv pip install -q --python "$V/bin/python" safetensors packaging; fi; }
if [ -f fetch20.py ]; then "$V/bin/python" fetch20.py || { echo "STOP: models"; exit 1; }; rm -f fetch20.py net20.py meta.json dl; rm -rf __pycache__; mv "$HERE/pack.tar.gz" "$HOME/.r8_pack.tar.gz" 2>/dev/null; rm -f "$HOME/.r8_pack.tar.gz"; fi
ls -la "$HERE" | head -20
claude auth status 2>/dev/null | grep -q '"loggedIn": true' || { echo "STOP: Claude Code is not signed in in WSL"; claude auth login; }
"$V/bin/python" -m scalpel run -- curl -sS -m 8 -o /dev/null https://arxiv.org && { echo "STOP: the block does not work"; exit 1; }
N=$(( $(nproc) / 3 )); [ $N -gt 6 ] && N=6; [ $N -lt 1 ] && N=1; M=$(( $(free -g | awk '/Mem/{print $7}') / 3 )); [ $M -lt $N ] && N=$M; [ $N -lt 1 ] && N=1
echo "== $N sessions at a time"; "$V/bin/python" run20.py $N "$HERE/out"; echo "ALL DONE"
